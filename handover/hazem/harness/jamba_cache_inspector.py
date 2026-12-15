from vllm.v1.kv_cache_interface import AttentionSpec, MambaSpec


class CacheInspector:
    def jamba_cache_layout(self):
        specs = self.get_kv_cache_spec()
        return {
            "attention_layers": sum(isinstance(spec, AttentionSpec) for spec in specs.values()),
            "mamba_layers": sum(isinstance(spec, MambaSpec) for spec in specs.values()),
        }
