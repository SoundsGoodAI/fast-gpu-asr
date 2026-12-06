// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Cohere

#include <NvInfer.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <new>

#include "plugin_namespace.h"

namespace fastgpuasr_tensorrt
{
using namespace nvinfer1;

// TensorRT loads every plugin library with global symbol visibility. Keep all
// implementation details local to this shared object.
namespace
{

// Single-query attention for autoregressive decoding: every batch row attends
// with one query token per head to the first ``lengths[row]`` key/value
// positions of its cache. Grouped-query attention shares one key/value head
// among ``heads / kv_heads`` consecutive query heads. Scores use the default
// 1 / sqrt(head_dim) scale; softmax runs in FP32.
//
// ``decode_attention`` inputs: query (B, H, 1, D), keys (B, KV, S, D), values
// (B, KV, S, D), and valid lengths (B) int32. Output: (B, H, 1, D). D must be 128.
//
// ``decode_self_attention`` first writes this step's key and value (B, KV, 1, D)
// into the caches at each row's int64 position, then attends to positions
// 0..position. Inputs: query, new keys, new values, key cache, value cache,
// positions (B). Outputs: attention (B, H, 1, D) and the updated caches, which
// alias the cache inputs (in-place update).
//
// One block handles one (row, key/value head) pair and all its query heads.
// Each half warp reads one 256-byte key and value row per iteration (16 bytes
// per lane) and keeps an online-softmax state; the block merges its half-warp
// states in shared memory. Only valid positions are read.
constexpr char const* kCrossPluginName = "decode_attention";
constexpr char const* kSelfPluginName = "decode_self_attention";
constexpr char const* kPluginVersion = "1";
constexpr int32_t kCrossInputs = 4;
constexpr int32_t kSelfInputs = 6;
constexpr int32_t kMaxInputs = kSelfInputs;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kLaneDims = 8;
constexpr int32_t kRowLanes = kHeadDim / kLaneDims;
constexpr int32_t kWarps = 4;
constexpr int32_t kThreads = 32 * kWarps;
constexpr int32_t kSlots = kWarps * 32 / kRowLanes;
constexpr int32_t kMaxGroup = 8;
constexpr int32_t kMaxGridY = 65535;
constexpr int32_t kTactic = 1;
constexpr float kLog2E = 1.4426950408889634F;

constexpr bool isSupportedDataType(DataType type) noexcept
{
    return type == DataType::kFLOAT || type == DataType::kHALF || type == DataType::kBF16;
}

constexpr bool isSupportedGroup(int64_t group) noexcept
{
    return group == 1 || group == 2 || group == 4 || group == 8;
}

// Cache inputs start at index 1 (cross) or 3 (self); lengths/positions are last.
bool haveValidShapes(Dims const* inputs, Dims const& output, bool self) noexcept
{
    int32_t const cache = self ? 3 : 1;
    int32_t const lengths = self ? 5 : 3;
    if (inputs == nullptr || inputs[0].nbDims != 4 || inputs[cache].nbDims != 4
        || inputs[cache + 1].nbDims != 4 || inputs[lengths].nbDims != 1 || output.nbDims != 4)
    {
        return false;
    }
    Dims const& query = inputs[0];
    Dims const& keys = inputs[cache];
    for (int32_t index = 0; index < 4; ++index)
    {
        if (keys.d[index] != inputs[cache + 1].d[index] || query.d[index] != output.d[index]
            || keys.d[index] < 1 || query.d[index] < 1)
        {
            return false;
        }
        if (self
            && (inputs[1].nbDims != 4 || inputs[2].nbDims != 4
                || inputs[1].d[index] != (index == 2 ? 1 : keys.d[index])
                || inputs[2].d[index] != inputs[1].d[index]))
        {
            return false;
        }
    }
    return query.d[0] == keys.d[0] && query.d[0] == inputs[lengths].d[0] && query.d[0] <= kMaxGridY
           && query.d[2] == 1 && query.d[3] == kHeadDim && keys.d[3] == kHeadDim
           && query.d[1] % keys.d[1] == 0 && isSupportedGroup(query.d[1] / keys.d[1])
           && keys.d[2] <= std::numeric_limits<int32_t>::max() / kHeadDim;
}

template <typename T> __device__ __forceinline__ void loadRow(T const* source, float* values)
{
#pragma unroll
    for (int32_t index = 0; index < kLaneDims; ++index)
    {
        values[index] = static_cast<float>(source[index]);
    }
}

// 16-byte vector loads for the 16-bit types.
template <typename T, typename Pair>
__device__ __forceinline__ void loadPairs(T const* source, float* values)
{
    uint4 const raw = *reinterpret_cast<uint4 const*>(source);
    Pair const* pairs = reinterpret_cast<Pair const*>(&raw);
#pragma unroll
    for (int32_t index = 0; index < kLaneDims / 2; ++index)
    {
        values[2 * index] = static_cast<float>(pairs[index].x);
        values[2 * index + 1] = static_cast<float>(pairs[index].y);
    }
}

template <> __device__ __forceinline__ void loadRow<half>(half const* source, float* values)
{
    loadPairs<half, half2>(source, values);
}

template <>
__device__ __forceinline__ void loadRow<__nv_bfloat16>(__nv_bfloat16 const* source, float* values)
{
    loadPairs<__nv_bfloat16, __nv_bfloat162>(source, values);
}

struct DecodeArguments
{
    void const* query;
    void const* newKeys;   // self only: (B, KV, 1, D)
    void const* newValues; // self only
    void* keys;            // (B, KV, S, D); written in place by self attention
    void* values;
    void const* lengths; // cross: int32 valid lengths; self: int64 positions
    void* output;
    int32_t kvHeads;
    int32_t positions;
};

template <typename T, int32_t kGroup, bool kSelf>
__global__ void __launch_bounds__(kThreads) decodeAttention(DecodeArguments arguments)
{
    T const* const query = static_cast<T const*>(arguments.query);
    T* const output = static_cast<T*>(arguments.output);
    int32_t const kvHeads = arguments.kvHeads;
    int32_t const positions = arguments.positions;
    __shared__ float slotMax[kSlots][kGroup];
    __shared__ float slotSum[kSlots][kGroup];
    __shared__ float slotOut[kSlots][kGroup][kHeadDim];
    int32_t const kvHead = blockIdx.x;
    int32_t const row = blockIdx.y;
    int32_t const slot = threadIdx.x / kRowLanes;
    int32_t const dims = threadIdx.x % kRowLanes * kLaneDims;
    int64_t const cacheOffset =
        (static_cast<int64_t>(row) * kvHeads + kvHead) * positions * kHeadDim;
    T* const rowKeys = static_cast<T*>(arguments.keys) + cacheOffset + dims;
    T* const rowValues = static_cast<T*>(arguments.values) + cacheOffset + dims;
    int32_t length;
    if constexpr (kSelf)
    {
        // Positions outside the cache are not written; the row then attends to
        // the whole cache.
        int64_t const position = static_cast<int64_t const*>(arguments.lengths)[row];
        if (position >= 0 && position < positions && threadIdx.x < 2 * kRowLanes)
        {
            bool const isValue = threadIdx.x >= kRowLanes;
            int64_t const source = (static_cast<int64_t>(row) * kvHeads + kvHead) * kHeadDim + dims;
            T const* const update =
                static_cast<T const*>(isValue ? arguments.newValues : arguments.newKeys);
            T* const target = (isValue ? rowValues : rowKeys) + position * kHeadDim;
#pragma unroll
            for (int32_t index = 0; index < kLaneDims; ++index)
            {
                target[index] = update[source + index];
            }
        }
        length = static_cast<int32_t>(
            min(max(position + 1, int64_t{0}), static_cast<int64_t>(positions)));
        __syncthreads();
    }
    else
    {
        length = min(max(static_cast<int32_t const*>(arguments.lengths)[row], 0), positions);
    }
    float const scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    float q[kGroup][kLaneDims];
    float runningMax[kGroup];
    float runningSum[kGroup];
    float out[kGroup][kLaneDims];
#pragma unroll
    for (int32_t g = 0; g < kGroup; ++g)
    {
        int64_t const head = static_cast<int64_t>(row) * kvHeads * kGroup + kvHead * kGroup + g;
        loadRow<T>(query + head * kHeadDim + dims, q[g]);
#pragma unroll
        for (int32_t index = 0; index < kLaneDims; ++index)
        {
            q[g][index] *= scale;
            out[g][index] = 0.0F;
        }
        runningMax[g] = -INFINITY;
        runningSum[g] = 0.0F;
    }

    // The trip count is uniform within a warp, so the shuffles stay converged.
    int32_t const warpFirstSlot = threadIdx.x / 32 * (32 / kRowLanes);
    for (int32_t first = warpFirstSlot; first < length; first += kSlots)
    {
        int32_t const position = first + slot - warpFirstSlot;
        bool const valid = position < length;
        float key[kLaneDims];
        float value[kLaneDims];
        if (valid)
        {
            loadRow<T>(rowKeys + static_cast<int64_t>(position) * kHeadDim, key);
            loadRow<T>(rowValues + static_cast<int64_t>(position) * kHeadDim, value);
        }
#pragma unroll
        for (int32_t g = 0; g < kGroup; ++g)
        {
            float score = 0.0F;
            if (valid)
            {
#pragma unroll
                for (int32_t index = 0; index < kLaneDims; ++index)
                {
                    score = fmaf(q[g][index], key[index], score);
                }
            }
#pragma unroll
            for (int32_t offset = kRowLanes / 2; offset > 0; offset /= 2)
            {
                score += __shfl_xor_sync(0xffffffffU, score, offset);
            }
            if (valid)
            {
                float const nextMax = fmaxf(runningMax[g], score);
                float const correction = exp2f(runningMax[g] - nextMax);
                float const weight = exp2f(score - nextMax);
                runningSum[g] = fmaf(runningSum[g], correction, weight);
#pragma unroll
                for (int32_t index = 0; index < kLaneDims; ++index)
                {
                    out[g][index] = fmaf(out[g][index], correction, weight * value[index]);
                }
                runningMax[g] = nextMax;
            }
        }
    }

#pragma unroll
    for (int32_t g = 0; g < kGroup; ++g)
    {
        if (dims == 0)
        {
            slotMax[slot][g] = runningMax[g];
            slotSum[slot][g] = runningSum[g];
        }
#pragma unroll
        for (int32_t index = 0; index < kLaneDims; ++index)
        {
            slotOut[slot][g][dims + index] = out[g][index];
        }
    }
    __syncthreads();

    for (int32_t index = threadIdx.x; index < kGroup * kHeadDim; index += blockDim.x)
    {
        int32_t const g = index / kHeadDim;
        int32_t const dim = index % kHeadDim;
        float maximum = -INFINITY;
#pragma unroll
        for (int32_t s = 0; s < kSlots; ++s)
        {
            maximum = fmaxf(maximum, slotMax[s][g]);
        }
        float sum = 0.0F;
        float total = 0.0F;
        if (maximum != -INFINITY)
        {
#pragma unroll
            for (int32_t s = 0; s < kSlots; ++s)
            {
                float const weight = exp2f(slotMax[s][g] - maximum);
                sum = fmaf(slotSum[s][g], weight, sum);
                total = fmaf(slotOut[s][g][dim], weight, total);
            }
        }
        int64_t const head = static_cast<int64_t>(row) * kvHeads * kGroup + kvHead * kGroup + g;
        output[head * kHeadDim + dim] = static_cast<T>(sum > 0.0F ? total / sum : 0.0F);
    }
}

template <typename T, bool kSelf>
void launchDecodeAttention(
    int32_t group, dim3 grid, DecodeArguments const& arguments, cudaStream_t stream)
{
    switch (group)
    {
    case 1: decodeAttention<T, 1, kSelf><<<grid, kThreads, 0, stream>>>(arguments); break;
    case 2: decodeAttention<T, 2, kSelf><<<grid, kThreads, 0, stream>>>(arguments); break;
    case 4: decodeAttention<T, 4, kSelf><<<grid, kThreads, 0, stream>>>(arguments); break;
    default: decodeAttention<T, 8, kSelf><<<grid, kThreads, 0, stream>>>(arguments); break;
    }
}

template <typename T>
void launchDecodeAttention(
    bool self, int32_t group, dim3 grid, DecodeArguments const& arguments, cudaStream_t stream)
{
    if (self)
    {
        launchDecodeAttention<T, true>(group, grid, arguments, stream);
    }
    else
    {
        launchDecodeAttention<T, false>(group, grid, arguments, stream);
    }
}

class DecodeAttentionPlugin final : public IPluginV3,
                                    public IPluginV3OneCore,
                                    public IPluginV3OneBuildV2,
                                    public IPluginV3OneRuntime
{
  public:
    explicit DecodeAttentionPlugin(bool self) noexcept
        : mSelf(self), mInputs(self ? kSelfInputs : kCrossInputs), mOutputs(self ? 3 : 1)
    {
        mFields = {0, nullptr};
    }

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override
    {
        switch (type)
        {
        case PluginCapabilityType::kBUILD: return static_cast<IPluginV3OneBuildV2*>(this);
        case PluginCapabilityType::kRUNTIME: return static_cast<IPluginV3OneRuntime*>(this);
        case PluginCapabilityType::kCORE: return static_cast<IPluginV3OneCore*>(this);
        default: return nullptr;
        }
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) DecodeAttentionPlugin(mSelf); }

    char const* getPluginName() const noexcept override
    {
        return mSelf ? kSelfPluginName : kCrossPluginName;
    }

    char const* getPluginVersion() const noexcept override { return kPluginVersion; }

    char const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    int32_t getNbOutputs() const noexcept override { return mOutputs; }

    // The updated caches of self attention alias the cache inputs.
    int32_t getAliasedInput(int32_t outputIndex) noexcept override
    {
        return mSelf && (outputIndex == 1 || outputIndex == 2) ? outputIndex + 2 : -1;
    }

    int32_t configurePlugin(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
        DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) noexcept override
    {
        if (inputs == nullptr || outputs == nullptr || nbInputs != mInputs || nbOutputs != mOutputs)
        {
            return 1;
        }
        PluginTensorDesc descs[kMaxInputs]{};
        Dims minInputs[kMaxInputs]{};
        Dims optInputs[kMaxInputs]{};
        Dims maxInputs[kMaxInputs]{};
        for (int32_t index = 0; index < mInputs; ++index)
        {
            descs[index] = inputs[index].desc;
            minInputs[index] = inputs[index].min;
            optInputs[index] = inputs[index].opt;
            maxInputs[index] = inputs[index].max;
        }
        return haveValidTypes(descs, outputs[0].desc)
                       && haveValidShapes(minInputs, outputs[0].min, mSelf)
                       && haveValidShapes(optInputs, outputs[0].opt, mSelf)
                       && haveValidShapes(maxInputs, outputs[0].max, mSelf)
                   ? 0
                   : 1;
    }

    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs, DataType const* inputTypes,
        int32_t nbInputs) const noexcept override
    {
        if (outputTypes == nullptr || inputTypes == nullptr || nbInputs != mInputs
            || nbOutputs != mOutputs || !isSupportedDataType(inputTypes[0])
            || inputTypes[mInputs - 1] != lengthType())
        {
            return 1;
        }
        for (int32_t index = 1; index < mInputs - 1; ++index)
        {
            if (inputTypes[index] != inputTypes[0])
            {
                return 1;
            }
        }
        for (int32_t index = 0; index < mOutputs; ++index)
        {
            outputTypes[index] = inputTypes[0];
        }
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs,
        int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs,
        IExprBuilder& exprBuilder) noexcept override
    {
        static_cast<void>(shapeInputs);
        static_cast<void>(exprBuilder);
        if (inputs == nullptr || outputs == nullptr || nbInputs != mInputs || nbOutputs != mOutputs
            || nbShapeInputs != 0 || inputs[0].nbDims != 4)
        {
            return 1;
        }
        outputs[0] = inputs[0];
        if (mSelf)
        {
            outputs[1] = inputs[3];
            outputs[2] = inputs[4];
        }
        return 0;
    }

    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
        int32_t nbInputs, int32_t nbOutputs) noexcept override
    {
        if (inOut == nullptr || nbInputs != mInputs || nbOutputs != mOutputs || pos < 0
            || pos >= mInputs + mOutputs)
        {
            return false;
        }
        auto const& desc = inOut[pos].desc;
        if (desc.format != TensorFormat::kLINEAR)
        {
            return false;
        }
        if (pos == mInputs - 1)
        {
            return desc.type == lengthType();
        }
        return isSupportedDataType(desc.type) && (pos == 0 || desc.type == inOut[0].desc.type);
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*,
        int32_t) const noexcept override
    {
        return 0;
    }

    int32_t getNbTactics() noexcept override { return 1; }

    int32_t getValidTactics(int32_t* tactics, int32_t nbTactics) noexcept override
    {
        if (tactics == nullptr || nbTactics != 1)
        {
            return 1;
        }
        tactics[0] = kTactic;
        return 0;
    }

    int32_t setTactic(int32_t tactic) noexcept override { return tactic == kTactic ? 0 : 1; }

    char const* getTimingCacheID() noexcept override { return getPluginName(); }

    int32_t onShapeChange(PluginTensorDesc const* inputs, int32_t nbInputs,
        PluginTensorDesc const* outputs, int32_t nbOutputs) noexcept override
    {
        if (inputs == nullptr || outputs == nullptr || nbInputs != mInputs || nbOutputs != mOutputs
            || !haveValidTypes(inputs, outputs[0]))
        {
            return 1;
        }
        Dims shapes[kMaxInputs]{};
        for (int32_t index = 0; index < mInputs; ++index)
        {
            shapes[index] = inputs[index].dims;
        }
        return haveValidShapes(shapes, outputs[0].dims, mSelf) ? 0 : 1;
    }

    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace,
        cudaStream_t stream) noexcept override
    {
        static_cast<void>(workspace);
        if (inputDesc == nullptr || outputDesc == nullptr || inputs == nullptr
            || outputs == nullptr)
        {
            return 1;
        }
        for (int32_t index = 0; index < mInputs; ++index)
        {
            if (inputs[index] == nullptr)
            {
                return 1;
            }
        }
        for (int32_t index = 0; index < mOutputs; ++index)
        {
            if (outputs[index] == nullptr)
            {
                return 1;
            }
        }
        if (onShapeChange(inputDesc, mInputs, outputDesc, mOutputs) != 0
            || cudaPeekAtLastError() != cudaSuccess)
        {
            return 1;
        }

        int32_t const cache = mSelf ? 3 : 1;
        DecodeArguments arguments{};
        arguments.query = inputs[0];
        arguments.newKeys = mSelf ? inputs[1] : nullptr;
        arguments.newValues = mSelf ? inputs[2] : nullptr;
        // Aliased outputs share the cache input memory; write through the outputs.
        arguments.keys = mSelf ? outputs[1] : const_cast<void*>(inputs[1]);
        arguments.values = mSelf ? outputs[2] : const_cast<void*>(inputs[2]);
        arguments.lengths = inputs[mInputs - 1];
        arguments.output = outputs[0];
        arguments.kvHeads = static_cast<int32_t>(inputDesc[cache].dims.d[1]);
        arguments.positions = static_cast<int32_t>(inputDesc[cache].dims.d[2]);
        int32_t const group = static_cast<int32_t>(inputDesc[0].dims.d[1]) / arguments.kvHeads;
        dim3 const grid(static_cast<uint32_t>(arguments.kvHeads),
            static_cast<uint32_t>(inputDesc[0].dims.d[0]));
        switch (inputDesc[0].type)
        {
        case DataType::kHALF:
            launchDecodeAttention<half>(mSelf, group, grid, arguments, stream);
            break;
        case DataType::kBF16:
            launchDecodeAttention<__nv_bfloat16>(mSelf, group, grid, arguments, stream);
            break;
        default: launchDecodeAttention<float>(mSelf, group, grid, arguments, stream);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : 1;
    }

    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }

    PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mFields; }

  private:
    DataType lengthType() const noexcept { return mSelf ? DataType::kINT64 : DataType::kINT32; }

    bool haveValidTypes(
        PluginTensorDesc const* inputs, PluginTensorDesc const& output) const noexcept
    {
        DataType const type = inputs[0].type;
        for (int32_t index = 0; index < mInputs - 1; ++index)
        {
            if (inputs[index].type != type || inputs[index].format != TensorFormat::kLINEAR)
            {
                return false;
            }
        }
        return isSupportedDataType(type) && inputs[mInputs - 1].type == lengthType()
               && inputs[mInputs - 1].format == TensorFormat::kLINEAR && output.type == type
               && output.format == TensorFormat::kLINEAR;
    }

    bool mSelf;
    int32_t mInputs;
    int32_t mOutputs;
    PluginFieldCollection mFields{};
};

class DecodeAttentionPluginCreator final : public IPluginCreatorV3One
{
  public:
    explicit DecodeAttentionPluginCreator(bool self) noexcept : mSelf(self)
    {
        mFields = {0, nullptr};
    }

    char const* getPluginName() const noexcept override
    {
        return mSelf ? kSelfPluginName : kCrossPluginName;
    }

    char const* getPluginVersion() const noexcept override { return kPluginVersion; }

    char const* getPluginNamespace() const noexcept override { return kPluginNamespace; }

    PluginFieldCollection const* getFieldNames() noexcept override { return &mFields; }

    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fields,
        TensorRTPhase phase) noexcept override
    {
        static_cast<void>(name);
        static_cast<void>(phase);
        if (fields != nullptr && fields->nbFields != 0)
        {
            return nullptr;
        }
        return new (std::nothrow) DecodeAttentionPlugin(mSelf);
    }

  private:
    bool mSelf;
    PluginFieldCollection mFields{};
};
} // namespace
} // namespace fastgpuasr_tensorrt

extern "C" bool initFastGpuAsrDecodeAttentionPlugin() noexcept
{
    using namespace fastgpuasr_tensorrt;

    // Builder and runtime use distinct registries. Treat an existing matching
    // creator as success so repeated package imports remain idempotent.
    static DecodeAttentionPluginCreator runtimeCreators[2]{
        DecodeAttentionPluginCreator(false), DecodeAttentionPluginCreator(true)};
    static DecodeAttentionPluginCreator builderCreators[2]{
        DecodeAttentionPluginCreator(false), DecodeAttentionPluginCreator(true)};
    auto ensureRegistered =
        [](IPluginRegistry* registry, DecodeAttentionPluginCreator& creator) noexcept
    {
        if (registry == nullptr)
        {
            return false;
        }
        char const* name = creator.getPluginName();
        if (registry->getCreator(name, kPluginVersion, kPluginNamespace) != nullptr)
        {
            return true;
        }
        return registry->registerCreator(creator, kPluginNamespace)
               || registry->getCreator(name, kPluginVersion, kPluginNamespace) != nullptr;
    };

    auto* builderRegistry =
        nvinfer1::getBuilderPluginRegistry(nvinfer1::EngineCapability::kSTANDARD);
    bool registered = true;
    for (int32_t index = 0; index < 2; ++index)
    {
        registered = ensureRegistered(getPluginRegistry(), runtimeCreators[index]) && registered;
        registered = ensureRegistered(builderRegistry, builderCreators[index]) && registered;
    }
    return registered;
}
