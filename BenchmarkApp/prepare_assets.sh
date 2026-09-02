#!/bin/zsh
set -euo pipefail

script_dir="${0:A:h}"
assets_dir="${script_dir}/LocalModels"
mlx_model_dir="${DFN_MLX_MODEL_DIR:-}"
coreml_model_dir="${DFN_COREML_MODEL_DIR:-}"
audio_source="${DFN_BENCHMARK_AUDIO:-}"
bundle_id_prefix="${DFN_BENCHMARK_BUNDLE_ID_PREFIX:-org.deepfilternet}"
ios_bundle_id="${DFN_BENCHMARK_IOS_BUNDLE_ID:-}"
macos_bundle_id="${DFN_BENCHMARK_MACOS_BUNDLE_ID:-}"
development_team="${DFN_DEVELOPMENT_TEAM:-}"

usage() {
    cat <<EOF
Usage: ./prepare_assets.sh [options]

Options:
  --mlx-model-dir PATH       Optional directory containing config.json and model.safetensors
  --coreml-model-dir PATH    Optional directory containing the streaming .mlpackage and auxiliary.npz
  --audio PATH               48 kHz mono WAV used by the live benchmark (required)
  --bundle-id-prefix ID      Bundle ID prefix (default: ${bundle_id_prefix})
  --ios-bundle-id ID         Complete iOS bundle ID (default: <prefix>.DeepFilterNetLiveBenchmark)
  --macos-bundle-id ID       Complete macOS bundle ID (default: <prefix>.DeepFilterNetLiveBenchmarkMac)
  --development-team ID      Optional Apple development team used for code signing
  -h, --help                 Show this help

When model paths are omitted, the self-contained Core ML model is downloaded
from iky1e/DeepFilterNet3-Streaming-CoreML. DFN_* environment variables are
also supported.
EOF
}

while (( $# > 0 )); do
    case "$1" in
        --mlx-model-dir)
            mlx_model_dir="$2"
            shift 2
            ;;
        --coreml-model-dir)
            coreml_model_dir="$2"
            shift 2
            ;;
        --audio)
            audio_source="$2"
            shift 2
            ;;
        --bundle-id-prefix)
            bundle_id_prefix="$2"
            shift 2
            ;;
        --ios-bundle-id)
            ios_bundle_id="$2"
            shift 2
            ;;
        --macos-bundle-id)
            macos_bundle_id="$2"
            shift 2
            ;;
        --development-team)
            development_team="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            print -u2 "Unknown option: $1"
            usage >&2
            exit 2
            ;;
    esac
done

ios_bundle_id="${ios_bundle_id:-${bundle_id_prefix}.DeepFilterNetLiveBenchmark}"
macos_bundle_id="${macos_bundle_id:-${bundle_id_prefix}.DeepFilterNetLiveBenchmarkMac}"

if [[ -z "${audio_source}" ]]; then
    print -u2 "--audio or DFN_BENCHMARK_AUDIO is required"
    exit 2
fi
if [[ -z "${mlx_model_dir}" || -z "${coreml_model_dir}" ]]; then
    if ! command -v hf >/dev/null 2>&1; then
        print -u2 "hf is required to download default model assets"
        exit 1
    fi
    download_dir="${assets_dir}/DownloadedModel"
    hf download iky1e/DeepFilterNet3-Streaming-CoreML --local-dir "${download_dir}"
    mlx_model_dir="${mlx_model_dir:-${download_dir}}"
    coreml_model_dir="${coreml_model_dir:-${download_dir}}"
fi

required_files=(
    "${mlx_model_dir}/config.json"
    "${mlx_model_dir}/model.safetensors"
    "${coreml_model_dir}/DeepFilterNet3-Streaming.mlpackage"
    "${coreml_model_dir}/auxiliary.npz"
    "${audio_source}"
)
for path in "${required_files[@]}"; do
    if [[ ! -e "${path}" ]]; then
        print -u2 "Required benchmark asset not found: ${path}"
        exit 1
    fi
done
if ! command -v xcodegen >/dev/null 2>&1; then
    print -u2 "xcodegen is required to generate the benchmark project."
    exit 1
fi

mkdir -p "${assets_dir}/DeepFilterNet3-MLX"
cp "${mlx_model_dir}/config.json" "${assets_dir}/DeepFilterNet3-MLX/config.json"
cp "${mlx_model_dir}/model.safetensors" "${assets_dir}/DeepFilterNet3-MLX/model.safetensors"
rm -rf "${assets_dir}/DeepFilterNet3-Streaming.mlpackage"
cp -R "${coreml_model_dir}/DeepFilterNet3-Streaming.mlpackage" "${assets_dir}/DeepFilterNet3-Streaming.mlpackage"
cp "${coreml_model_dir}/auxiliary.npz" "${assets_dir}/auxiliary.npz"
cp "${audio_source}" "${assets_dir}/input.wav"

cd "${script_dir}"
export DFN_BENCHMARK_BUNDLE_ID_PREFIX="${bundle_id_prefix}"
export DFN_BENCHMARK_IOS_BUNDLE_ID="${ios_bundle_id}"
export DFN_BENCHMARK_MACOS_BUNDLE_ID="${macos_bundle_id}"
export DFN_DEVELOPMENT_TEAM="${development_team}"
ignore_file="${assets_dir}/.gitignore"
saved_ignore="${script_dir}/.LocalModels.gitignore.xcodegen"
mv "${ignore_file}" "${saved_ignore}"
trap 'mv "${saved_ignore}" "${ignore_file}"' EXIT
xcodegen generate
mv "${saved_ignore}" "${ignore_file}"
trap - EXIT
echo "Prepared local benchmark assets and generated DeepFilterNetLiveBenchmark.xcodeproj"
