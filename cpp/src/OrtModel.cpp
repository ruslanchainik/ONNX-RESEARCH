#include "IModel.hpp"
#include "ModelFactory.hpp"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

class OrtModel final : public IModel {
public:
    explicit OrtModel(const std::string& model_path)
        : env_(ORT_LOGGING_LEVEL_WARNING, "onnx_bench"),
          memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);
        opts.SetInterOpNumThreads(1);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
        std::wstring wpath(model_path.begin(), model_path.end());
        session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), opts);
#else
        session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), opts);
#endif

        Ort::AllocatorWithDefaultOptions alloc;

        // Snapshot I/O names into std::string. AllocatedStringPtr can't be
        // default-constructed (its deleter holds the allocator), so we don't
        // try to keep one as a member.
        {
            auto p = session_->GetInputNameAllocated(0, alloc);
            input_name_ = p.get();
        }

        // Locate input feature count. Keep TypeInfo alive while reading
        // shape — GetTensorTypeAndShapeInfo() returns a non-owning view.
        {
            Ort::TypeInfo in_type_info = session_->GetInputTypeInfo(0);
            auto in_shape = in_type_info.GetTensorTypeAndShapeInfo().GetShape();
            n_features_ = static_cast<std::size_t>(in_shape.back());
        }

        // Pick the primary output: prefer one with rank 2 and a static class
        // dimension (RF/MLP both have this). Otherwise default to index 0.
        std::size_t n_outputs = session_->GetOutputCount();
        int chosen = -1;
        for (std::size_t i = 0; i < n_outputs; ++i) {
            Ort::TypeInfo ti = session_->GetOutputTypeInfo(i);
            auto shape = ti.GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() == 2 && shape[1] > 0) {
                chosen = static_cast<int>(i);
                n_output_classes_ = static_cast<std::size_t>(shape[1]);
                break;
            }
        }
        if (chosen < 0) {
            chosen = 0;
            Ort::TypeInfo ti = session_->GetOutputTypeInfo(0);
            auto shape = ti.GetTensorTypeAndShapeInfo().GetShape();
            n_output_classes_ = shape.empty() ? 1 : static_cast<std::size_t>(shape.back());
        }
        {
            auto p = session_->GetOutputNameAllocated(chosen, alloc);
            output_name_ = p.get();
        }

        name_ = "ort:" + model_path;
        std::fprintf(stderr, "[OrtModel] input='%s' n_features=%zu output='%s' n_outputs=%zu\n",
                     input_name_.c_str(), n_features_,
                     output_name_.c_str(), n_output_classes_);
    }

    std::vector<float> Predict(const float* input,
                               std::size_t batch_size) const override {
        std::array<int64_t, 2> shape{static_cast<int64_t>(batch_size),
                                     static_cast<int64_t>(n_features_)};
        Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
            memory_info_,
            const_cast<float*>(input),
            batch_size * n_features_,
            shape.data(),
            shape.size());

        const char* in_names[] = {input_name_.c_str()};
        const char* out_names[] = {output_name_.c_str()};

        auto outputs = session_->Run(Ort::RunOptions{nullptr},
                                     in_names, &in_tensor, 1,
                                     out_names, 1);

        const float* data = outputs.front().GetTensorData<float>();
        std::size_t n = batch_size * n_output_classes_;
        return std::vector<float>(data, data + n);
    }

    std::size_t NumFeatures() const override { return n_features_; }
    std::size_t NumOutputs() const override { return n_output_classes_; }
    const std::string& Name() const override { return name_; }

private:
    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> session_;

    std::string input_name_;
    std::string output_name_;

    std::size_t n_features_ = 0;
    std::size_t n_output_classes_ = 0;
    std::string name_;
};

// Self-register the "ort" builder. Anchor-pulled by referencing the symbol
// from main, so the linker keeps it even in static-archive scenarios.
ModelRegistrar registrar_ort{"ort", [](const std::string& path) {
    return std::unique_ptr<IModel>(new OrtModel(path));
}};

}  // namespace

// Anchor symbol so main can force-link this translation unit.
extern "C" void onnx_bench_register_ort() { (void)&registrar_ort; }
