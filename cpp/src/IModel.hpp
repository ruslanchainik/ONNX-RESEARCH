#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Engine-agnostic inference interface.
//
// Inputs and outputs are flat float32 buffers in row-major order. Concrete
// engines (ONNX Runtime today, potentially LibTorch or a hand-rolled
// classifier tomorrow) implement Predict for their underlying format.
class IModel {
public:
    virtual ~IModel() = default;

    // Run inference on `batch_size` rows of `n_features` floats laid out
    // contiguously in `input`. Returns the engine's primary output flattened
    // row-major (e.g. for a classifier with C classes: batch_size * C floats).
    virtual std::vector<float> Predict(const float* input,
                                       std::size_t batch_size) const = 0;

    virtual std::size_t NumFeatures() const = 0;
    virtual std::size_t NumOutputs() const = 0;
    virtual const std::string& Name() const = 0;
};
