#include "ModelFactory.hpp"

#include <stdexcept>

ModelFactory& ModelFactory::Instance() {
    static ModelFactory inst;
    return inst;
}

void ModelFactory::Register(const std::string& kind, Builder builder) {
    builders_[kind] = std::move(builder);
}

std::unique_ptr<IModel> ModelFactory::Create(const std::string& kind,
                                             const std::string& path) const {
    auto it = builders_.find(kind);
    if (it == builders_.end()) {
        throw std::runtime_error("ModelFactory: no builder registered for kind '" + kind + "'");
    }
    return it->second(path);
}

std::vector<std::string> ModelFactory::RegisteredKinds() const {
    std::vector<std::string> out;
    out.reserve(builders_.size());
    for (const auto& kv : builders_) out.push_back(kv.first);
    return out;
}
