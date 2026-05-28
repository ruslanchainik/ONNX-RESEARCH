#pragma once

#include "IModel.hpp"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

// Registry-based factory for IModel implementations.
//
// Engines self-register at static-init time (see OrtModel.cpp). Callers ask
// for a model by `kind` (e.g. "ort") and a path/identifier; the factory
// dispatches to the registered builder. This keeps `main` free of any
// engine-specific includes.
class ModelFactory {
public:
    using Builder = std::function<std::unique_ptr<IModel>(const std::string& path)>;

    static ModelFactory& Instance();

    void Register(const std::string& kind, Builder builder);
    std::unique_ptr<IModel> Create(const std::string& kind,
                                   const std::string& path) const;

    std::vector<std::string> RegisteredKinds() const;

private:
    ModelFactory() = default;
    std::unordered_map<std::string, Builder> builders_;
};

// Helper for static registration.
struct ModelRegistrar {
    ModelRegistrar(const std::string& kind, ModelFactory::Builder builder) {
        ModelFactory::Instance().Register(kind, std::move(builder));
    }
};
