# IGCA SPIR-V extensions

`IGCASPIRVExtensions.def` lists the SPIR-V extensions that each IGCA (Intel
Graphics Compute Architecture) target allows. clang-linker-wrapper uses it to
pass `llvm-spirv` the extensions of an `--offload-arch=igca_*` target.
`generate-igca-def.py` generates it from the IGCA grammar.

**`igca.grammar.json` is not the authority on IGCA targets.** It is a copy
of the IGCA grammar, which has not been published yet, without the objects it
skips and without its `todo` notes. Once the authoritative grammar is
published, `generate-igca-def.py` should fetch it from its URL, which it
already accepts as input, and this copy should be removed:

```
llvm/utils/igca/generate-igca-def.py <url of igca.grammar.json> \
    -o llvm/utils/igca/IGCASPIRVExtensions.def
```

`llvm/test/Other/igca-spirv-extensions-def.test` checks that the `.def` file
is up to date with the copy.
