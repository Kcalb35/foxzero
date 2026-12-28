# Run from the repository root. No writes to engine sources or training outputs.
$ErrorActionPreference='Stop'
if ($args.Count -lt 2) { throw 'run.ps1 GAMES CAPACITY [audit] [raw]' }
$proc = [System.Diagnostics.Process]::GetCurrentProcess()
$original = $proc.PriorityClass
try {
    $proc.PriorityClass = 'Idle'
    $lab='engine/target/ttlab'
    New-Item -ItemType Directory -Force "$lab/src" | Out-Null
    Copy-Item engine/src/* "$lab/src" -Recurse -Force
    Copy-Item engine/Cargo.toml,engine/Cargo.lock $lab -Force
    Copy-Item engine/examples/common/mod.rs "$lab/src/common.rs"
    Add-Content "$lab/Cargo.toml" '
hashbrown = {version="=0.17.2", default-features=false}'
    Get-Content experiments/tt/key.rs | Add-Content "$lab/src/solo.rs"
    Copy-Item experiments/tt/main.rs "$lab/src/main.rs"
    Add-Content "$lab/Cargo.toml" '[features]
raw=[]'
    $flags = @()
    if ($args -contains 'raw') { $flags = @('--features','raw') }
    Add-Content "$lab/src/search.rs" "impl Search<'_> {pub fn experiment_capacity(&self)->usize{self.cache.capacity()} pub fn expected(&self,s:&State)->u32{self.cache[s].to_bits()}}"
    Add-Content "$lab/Cargo.toml" '[[bin]]
name="ttbench"
path="src/main.rs"'
    cargo build --offline --release -j1 --manifest-path "$lab/Cargo.toml" --bin ttbench @flags
    if ($LASTEXITCODE) {throw 'build failed'}
    & "$lab/target/release/ttbench.exe" @args
    if ($LASTEXITCODE) {throw 'benchmark failed'}
} finally {
    $proc.PriorityClass = $original
}
