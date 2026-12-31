cmake_minimum_required(VERSION 3.20)
project(yue2_cpp VERSION 0.3.12 LANGUAGES C CXX)

include(CTest)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

option(YUE2_CUDA "Build the GGML CUDA backend" OFF)
option(YUE2_VULKAN "Build the GGML Vulkan backend" OFF)
option(YUE2_METAL "Build the GGML Metal backend" OFF)
option(YUE2_HIP "Build the GGML HIP/ROCm backend" OFF)
option(YUE2_BUILD_TOOLS "Build command-line tools" ON)
option(YUE2_BUILD_TESTS "Build unit tests" ${BUILD_TESTING})
option(YUE2_BUILD_SHARED "Build the stable C ABI shared library" ON)

if(YUE2_BUILD_TOOLS OR YUE2_BUILD_TESTS)
    add_library(yue2-server-support STATIC
        tools/server/base64.cpp
        tools/server/flac.cpp
        tools/server/http.cpp
        tools/server/json.cpp
        tools/server/multipart.cpp
        tools/server/policy.cpp
        tools/server/prompts.cpp
    )
    target_include_directories(yue2-server-support PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
    )
    if(WIN32)
        target_link_libraries(yue2-server-support PUBLIC ws2_32)
    endif()
endif()

if(YUE2_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    # ggml leaves CUDA graphs off outside llama.cpp. Without them every decode
    # step launches its ~1000 kernels one at a time: on an RTX 5070, 1000
    # semantic tokens took 10.8 s instead of 6.9, and 19.6 instead of 9.0 with
    # the instrumental LoRA bound.
    set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
endif()
if(YUE2_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()
if(YUE2_METAL)
    set(GGML_METAL ON CACHE BOOL "" FORCE)
endif()
if(YUE2_HIP)
    set(GGML_HIP ON CACHE BOOL "" FORCE)
endif()

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
        message(STATUS "Initializing ggml submodule")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive ggml
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
        message(FATAL_ERROR "ggml is missing; run git submodule update --init --recursive")
    endif()
endif()

# ggml's asserts put __FILE__ in the binary: a path from the repository's root, not from the build machine's home folder.
# MSVC has no documented option for this.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT MSVC)
    foreach(_language C CXX OBJC OBJCXX)
        add_compile_options("$<$<COMPILE_LANGUAGE:${_language}>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
    endforeach()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
endif()
add_subdirectory(ggml)

add_library(yue2 STATIC
    src/autoregressive.cpp
    src/audio.cpp
    src/continuation_splice.cpp
    src/generation.cpp
    src/abc_score.cpp
    src/generation_pipeline.cpp
    src/instrumental_transfer.cpp
    src/lora.cpp
    src/nar_training.cpp
    src/ar_training.cpp
    src/mert2_encoder.cpp
    src/mert2_frontend.cpp
    src/semantic_level.cpp
    src/quantize.cpp
    src/runtime_info.cpp
    src/score_midi.cpp
    src/score_transform.cpp
    src/rephrase.cpp
    src/sheetsage2_tokens.cpp
    src/tokenizer.cpp
    src/transcription.cpp
    src/vae.cpp
    src/vae_encoder.cpp
)
set_target_properties(yue2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(yue2 PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
# dr_flac decodes uploaded FLAC; see third_party/dr_libs/README.md.
target_include_directories(yue2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/dr_libs)
# project(VERSION) above is the one place the version is written. The engine
# reports it (yue2::version(), --version, /health), and ci/package-windows.ps1
# refuses a release tag that does not match it.
target_compile_definitions(yue2 PRIVATE YUE2_VERSION_STRING="${PROJECT_VERSION}")
target_link_libraries(yue2 PUBLIC ggml)

if(YUE2_BUILD_SHARED)
    add_library(yue2_shared SHARED src/c_api.cpp)
    target_compile_definitions(yue2_shared PRIVATE YUE2_BUILD_DLL)
    target_include_directories(yue2_shared PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_link_libraries(yue2_shared PRIVATE yue2)
    set_target_properties(yue2_shared PROPERTIES OUTPUT_NAME yue2)
    if(WIN32)
        # Keep the import library distinct from the static yue2.lib while the
        # runtime artifact remains yue2.dll.
        set_target_properties(yue2_shared PROPERTIES ARCHIVE_OUTPUT_NAME yue2-dll)
    endif()
endif()

if(YUE2_BUILD_TOOLS OR YUE2_BUILD_TESTS)
    # The native training workflow (yue2-train-run), which replaced the Python
    # training orchestration.
    add_library(yue2-training-support STATIC
        tools/training/conditioning.cpp
        tools/training/dataset.cpp
        tools/training/driver.cpp
        tools/training/files.cpp
        tools/training/fitting.cpp
        tools/training/lora_import.cpp
        tools/training/preparation.cpp
        tools/training/process.cpp
        tools/training/publication.cpp
        tools/training/sha256.cpp
        tools/training/tokenizer_import.cpp
        tools/training/workflow.cpp
    )
    target_include_directories(yue2-training-support PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(yue2-training-support PUBLIC yue2 yue2-server-support)
endif()

if(YUE2_BUILD_TOOLS)
    add_executable(yue2-transcribe tools/yue2-transcribe.cpp)
    target_link_libraries(yue2-transcribe PRIVATE yue2)

    add_executable(yue2-semantic-tokenize tools/yue2-semantic-tokenize.cpp)
    target_link_libraries(yue2-semantic-tokenize PRIVATE yue2)

    add_executable(yue2-render-tokens tools/yue2-render-tokens.cpp)
    target_link_libraries(yue2-render-tokens PRIVATE yue2)

    add_executable(yue2-vae-encode tools/yue2-vae-encode.cpp)
    target_link_libraries(yue2-vae-encode PRIVATE yue2 yue2-server-support)

    add_executable(yue2-train-run tools/yue2-train-run.cpp)
    target_link_libraries(yue2-train-run PRIVATE yue2-training-support)

    # Imports LoRAs trained elsewhere (PEFT safetensors) as one listed style.
    add_executable(yue2-lora-convert tools/yue2-lora-convert.cpp)
    target_link_libraries(yue2-lora-convert PRIVATE yue2-training-support)

    # Converts a downloaded WannabeTokenizer V3 checkpoint for /continue.
    add_executable(yue2-tokenizer-convert tools/yue2-tokenizer-convert.cpp)
    target_link_libraries(yue2-tokenizer-convert PRIVATE yue2-training-support)

    add_executable(yue2-training-probe tools/yue2-training-probe.cpp)
    target_include_directories(yue2-training-probe PRIVATE src)
    target_link_libraries(yue2-training-probe PRIVATE yue2)

    add_executable(yue2-train tools/yue2-train.cpp)
    target_include_directories(yue2-train PRIVATE src)
    target_link_libraries(yue2-train PRIVATE yue2 yue2-server-support)

    add_executable(yue2-ar-train tools/yue2-ar-train.cpp)
    target_include_directories(yue2-ar-train PRIVATE src)
    target_link_libraries(yue2-ar-train PRIVATE yue2 yue2-server-support)

    add_executable(yue2-ar-sample tools/yue2-ar-sample.cpp)
    target_link_libraries(yue2-ar-sample PRIVATE yue2)

    add_executable(yue2-inspect-generation tools/yue2-inspect-generation.cpp)
    target_link_libraries(yue2-inspect-generation PRIVATE yue2)

    # yue2-quantize: K-quant/Q8_0 generation GGUFs; yue2-quant-check: per-tensor cosine.
    add_executable(yue2-quantize tools/yue2-quantize.cpp)
    target_link_libraries(yue2-quantize PRIVATE yue2)

    add_executable(yue2-quant-check tools/yue2-quant-check.cpp)
    target_link_libraries(yue2-quant-check PRIVATE yue2)

    # yue2-quant-eval: teacher-forced AR, fixed-noise flow and rendered comparisons.
    add_executable(yue2-quant-eval tools/yue2-quant-eval.cpp)
    target_link_libraries(yue2-quant-eval PRIVATE yue2)

    add_executable(yue2-generate tools/yue2-generate.cpp)
    target_link_libraries(yue2-generate PRIVATE yue2)

    add_executable(yue2-score tools/yue2-score.cpp)
    target_link_libraries(yue2-score PRIVATE yue2)

    set(YUE2_UI_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/yue2_ui_html.h")
    add_custom_command(
        OUTPUT "${YUE2_UI_HEADER}"
        COMMAND "${CMAKE_COMMAND}"
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tools/ui/index.html
            -DOUTPUT=${YUE2_UI_HEADER}
            -DSYMBOL=index_html
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_resource.cmake
        DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/tools/ui/index.html
            ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_resource.cmake
        VERBATIM
    )
    set(YUE2_TRAIN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/generated/yue2_train_html.h")
    add_custom_command(OUTPUT "${YUE2_TRAIN_HEADER}"
        COMMAND "${CMAKE_COMMAND}"
            -DINPUT=${CMAKE_CURRENT_SOURCE_DIR}/tools/ui/train.html
            -DOUTPUT=${YUE2_TRAIN_HEADER} -DSYMBOL=train_html
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_resource.cmake
        DEPENDS tools/ui/train.html cmake/embed_resource.cmake VERBATIM)
    add_executable(yue2-server tools/yue2-server.cpp "${YUE2_UI_HEADER}" "${YUE2_TRAIN_HEADER}")
    target_include_directories(yue2-server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(yue2-server PRIVATE yue2 yue2-server-support)
endif()

if(YUE2_BUILD_TESTS)
    function(yue2_enable_test_assertions target)
        if(MSVC)
            target_compile_options(${target} PRIVATE /UNDEBUG)
        else()
            target_compile_options(${target} PRIVATE -UNDEBUG)
        endif()
    endfunction()

    add_executable(yue2-training-sampler-test tests/training_sampler_test.cpp)
    target_include_directories(yue2-training-sampler-test PRIVATE src)
    yue2_enable_test_assertions(yue2-training-sampler-test)
    add_test(NAME yue2-training-sampler-test COMMAND yue2-training-sampler-test)

    add_executable(yue2-training-sample-store-test tests/training_sample_store_test.cpp)
    target_include_directories(yue2-training-sample-store-test PRIVATE src)
    yue2_enable_test_assertions(yue2-training-sample-store-test)
    add_test(NAME yue2-training-sample-store-test COMMAND yue2-training-sample-store-test)
    add_executable(yue2-training-cache-bytes-test tests/training_cache_bytes_test.cpp)
    target_include_directories(yue2-training-cache-bytes-test PRIVATE src)
    target_link_libraries(yue2-training-cache-bytes-test PRIVATE ggml)
    yue2_enable_test_assertions(yue2-training-cache-bytes-test)
    add_test(NAME yue2-training-cache-bytes-test COMMAND yue2-training-cache-bytes-test)
    add_executable(yue2-ar-teacher-cache-test tests/ar_teacher_cache_test.cpp)
    target_include_directories(yue2-ar-teacher-cache-test PRIVATE src include)
    target_link_libraries(yue2-ar-teacher-cache-test PRIVATE ggml)
    yue2_enable_test_assertions(yue2-ar-teacher-cache-test)
    add_test(NAME yue2-ar-teacher-cache-test COMMAND yue2-ar-teacher-cache-test)

    # Row-blocked AR attention against dense on every backend device; with
    # YUE2_AR_TEST_MODEL set it also compares the whole trainer.
    add_executable(yue2-ar-attention-test tests/ar_attention_test.cpp)
    target_include_directories(yue2-ar-attention-test PRIVATE src)
    target_link_libraries(yue2-ar-attention-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-ar-attention-test)
    add_test(NAME yue2-ar-attention-test COMMAND yue2-ar-attention-test)

    add_executable(yue2-dora-norm-test tests/dora_norm_test.cpp)
    target_include_directories(yue2-dora-norm-test PRIVATE src)
    target_link_libraries(yue2-dora-norm-test PRIVATE ggml)
    yue2_enable_test_assertions(yue2-dora-norm-test)
    add_test(NAME yue2-dora-norm-test COMMAND yue2-dora-norm-test)

    add_executable(yue2-audio-test tests/audio_test.cpp)
    target_link_libraries(yue2-audio-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-audio-test)
    add_test(NAME yue2-audio-test COMMAND yue2-audio-test)

    add_executable(yue2-continuation-splice-test tests/continuation_splice_test.cpp)
    target_link_libraries(yue2-continuation-splice-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-continuation-splice-test)
    add_test(NAME yue2-continuation-splice-test COMMAND yue2-continuation-splice-test)

    add_executable(yue2-mert2-frontend-test tests/mert2_frontend_test.cpp)
    target_link_libraries(yue2-mert2-frontend-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-mert2-frontend-test)
    add_test(NAME yue2-mert2-frontend-test COMMAND yue2-mert2-frontend-test)

    add_executable(yue2-semantic-level-test tests/semantic_level_test.cpp)
    target_link_libraries(yue2-semantic-level-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-semantic-level-test)
    add_test(NAME yue2-semantic-level-test COMMAND yue2-semantic-level-test)

    # This is a deliberately manual integration test because it loads the
    # 1.35 GB converted model and an official PyTorch fixture:
    # yue2-mert2-subsampler-test MODEL.gguf EXPECTED.f32
    add_executable(yue2-mert2-subsampler-test tests/mert2_subsampler_test.cpp)
    target_link_libraries(yue2-mert2-subsampler-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-mert2-subsampler-test)

    add_executable(yue2-sheetsage2-decoder-test tests/sheetsage2_decoder_test.cpp)
    target_link_libraries(yue2-sheetsage2-decoder-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-sheetsage2-decoder-test)

    # Manual real-weight smoke test of WAV -> MERT2 -> SheetSage2 -> ABC/MIDI:
    # yue2-transcription-integration-test MODEL.gguf
    add_executable(yue2-transcription-integration-test tests/transcription_integration_test.cpp)
    target_link_libraries(yue2-transcription-integration-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-transcription-integration-test)

    # Manual real-weight parity test against an official FP32 VAE fixture:
    # yue2-vae-decoder-test VAE.gguf LATENTS.f32 EXPECTED.f32 FRAMES [DEVICE]
    add_executable(yue2-vae-decoder-test tests/vae_decoder_test.cpp)
    target_link_libraries(yue2-vae-decoder-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-vae-decoder-test)

    add_executable(yue2-vae-encoder-test tests/vae_encoder_test.cpp)
    target_link_libraries(yue2-vae-encoder-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-vae-encoder-test)

    add_executable(yue2-tokenizer-test tests/tokenizer_test.cpp)
    target_link_libraries(yue2-tokenizer-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-tokenizer-test)
    add_test(NAME yue2-tokenizer-test COMMAND yue2-tokenizer-test)

    add_executable(yue2-transcription-json-test tests/transcription_json_test.cpp)
    target_link_libraries(yue2-transcription-json-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-transcription-json-test)
    add_test(NAME yue2-transcription-json-test COMMAND yue2-transcription-json-test)
    add_executable(yue2-transcription-tempo-test tests/transcription_tempo_test.cpp)
    target_link_libraries(yue2-transcription-tempo-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-transcription-tempo-test)
    add_test(NAME yue2-transcription-tempo-test COMMAND yue2-transcription-tempo-test)

    add_executable(yue2-midi-export-test tests/midi_export_test.cpp)
    target_link_libraries(yue2-midi-export-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-midi-export-test)
    add_test(NAME yue2-midi-export-test COMMAND yue2-midi-export-test)

    add_executable(yue2-lora-test tests/lora_test.cpp)
    target_include_directories(yue2-lora-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(yue2-lora-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-lora-test)
    add_test(NAME yue2-lora-test COMMAND yue2-lora-test)

    # Synthetic quantizer plan, layout, and quantized kernel test:
    # yue2-quantize-test [DEVICE]
    add_executable(yue2-quantize-test tests/quantize_test.cpp)
    target_include_directories(yue2-quantize-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(yue2-quantize-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-quantize-test)
    add_test(NAME yue2-quantize-test COMMAND yue2-quantize-test)

    add_executable(yue2-training-native-test tests/training_native_test.cpp)
    target_link_libraries(yue2-training-native-test PRIVATE yue2-training-support)
    target_compile_definitions(yue2-training-native-test PRIVATE YUE2_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    yue2_enable_test_assertions(yue2-training-native-test)
    # With the tools built, also check the score MIDI roundtrip and yue2-train's
    # progress events; YUE2_VAE_ENCODER_TEST_MODEL adds the VAE integration.
    set(YUE2_TRAINING_NATIVE_TEST_TOOLS)
    foreach(tool yue2-score yue2-train yue2-vae-encode)
        if(TARGET ${tool})
            list(APPEND YUE2_TRAINING_NATIVE_TEST_TOOLS $<TARGET_FILE:${tool}>)
        endif()
    endforeach()
    add_test(NAME yue2-training-native-test COMMAND yue2-training-native-test ${YUE2_TRAINING_NATIVE_TEST_TOOLS})

    add_executable(yue2-lora-import-test tests/lora_import_test.cpp)
    target_include_directories(yue2-lora-import-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(yue2-lora-import-test PRIVATE yue2-training-support)
    yue2_enable_test_assertions(yue2-lora-import-test)
    add_test(NAME yue2-lora-import-test COMMAND yue2-lora-import-test)

    add_executable(yue2-tokenizer-import-test tests/tokenizer_import_test.cpp)
    target_link_libraries(yue2-tokenizer-import-test PRIVATE yue2-training-support)
    yue2_enable_test_assertions(yue2-tokenizer-import-test)
    add_test(NAME yue2-tokenizer-import-test COMMAND yue2-tokenizer-import-test)

    add_executable(yue2-training-workflow-test tests/training_workflow_test.cpp)
    target_link_libraries(yue2-training-workflow-test PRIVATE yue2-training-support)
    yue2_enable_test_assertions(yue2-training-workflow-test)
    add_test(NAME yue2-training-workflow-test COMMAND yue2-training-workflow-test)

    add_executable(yue2-server-support-test tests/server_support_test.cpp)
    target_link_libraries(yue2-server-support-test PRIVATE yue2-server-support)
    yue2_enable_test_assertions(yue2-server-support-test)
    add_test(NAME yue2-server-support-test COMMAND yue2-server-support-test)

    if(WIN32 OR APPLE OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(yue2-training-owner-test tests/training_owner_test.cpp)
        target_include_directories(yue2-training-owner-test PRIVATE tools)
        target_link_libraries(yue2-training-owner-test PRIVATE yue2-server-support yue2-training-support)
        yue2_enable_test_assertions(yue2-training-owner-test)
        add_test(NAME yue2-training-owner-test COMMAND yue2-training-owner-test)
    endif()

    add_executable(yue2-server-progress-test tests/server_progress_test.cpp)
    target_link_libraries(yue2-server-progress-test PRIVATE yue2 yue2-server-support)
    yue2_enable_test_assertions(yue2-server-progress-test)
    add_test(NAME yue2-server-progress-test COMMAND yue2-server-progress-test)
    add_executable(yue2-flac-test tests/flac_test.cpp)
    target_link_libraries(yue2-flac-test PRIVATE yue2-server-support yue2)
    yue2_enable_test_assertions(yue2-flac-test)
    add_test(NAME yue2-flac-test COMMAND yue2-flac-test
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flac-reference-lpc.flac
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/flac-reference.wav)

    add_executable(yue2-runtime-info-test tests/runtime_info_test.cpp)
    target_link_libraries(yue2-runtime-info-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-runtime-info-test)
    add_test(NAME yue2-runtime-info-test COMMAND yue2-runtime-info-test)

    add_executable(yue2-instrumental-transfer-test tests/instrumental_transfer_test.cpp)
    target_link_libraries(yue2-instrumental-transfer-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-instrumental-transfer-test)
    add_test(NAME yue2-instrumental-transfer-test COMMAND yue2-instrumental-transfer-test)

    add_executable(yue2-score-transform-test tests/score_transform_test.cpp)
    target_link_libraries(yue2-score-transform-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-score-transform-test)
    add_test(NAME yue2-score-transform-test COMMAND yue2-score-transform-test)

    add_executable(yue2-planning-header-test tests/planning_header_test.cpp)
    target_link_libraries(yue2-planning-header-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-planning-header-test)
    add_test(NAME yue2-planning-header-test COMMAND yue2-planning-header-test)

    # Manual exact parity test against vectors emitted by the official Python
    # tokenizer: yue2-text-tokenizer-test QWEN.TIKTOKEN FIXTURE
    add_executable(yue2-text-tokenizer-test tests/text_tokenizer_test.cpp)
    target_link_libraries(yue2-text-tokenizer-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-text-tokenizer-test)

    # Manual upstream protocol parity test:
    # yue2-generation-protocol-test QWEN.TIKTOKEN FIXTURE
    add_executable(yue2-generation-protocol-test tests/generation_protocol_test.cpp)
    target_link_libraries(yue2-generation-protocol-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-generation-protocol-test)

    # Manual real-weight parity test:
    # yue2-autoregressive-test MODEL.gguf OFFICIAL_LOGITS.bin [DEVICE]
    add_executable(yue2-autoregressive-test tests/autoregressive_test.cpp)
    target_link_libraries(yue2-autoregressive-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-autoregressive-test)

    # Manual real-weight NAR/flow parity test:
    # yue2-flow-test MODEL.gguf VAE.gguf OFFICIAL_FLOW.bin [DEVICE]
    add_executable(yue2-flow-test tests/flow_test.cpp)
    target_link_libraries(yue2-flow-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-flow-test)

    # Manual real-weight text/score -> semantic -> flow -> VAE smoke test:
    # yue2-generation-integration-test MODEL.gguf VAE.gguf QWEN.TIKTOKEN [DEVICE] [LORA.gguf]
    add_executable(yue2-generation-integration-test tests/generation_integration_test.cpp)
    target_link_libraries(yue2-generation-integration-test PRIVATE yue2)
    yue2_enable_test_assertions(yue2-generation-integration-test)

    if(YUE2_BUILD_SHARED)
        add_executable(yue2-c-api-test tests/c_api_test.c)
        target_link_libraries(yue2-c-api-test PRIVATE yue2_shared)
        add_test(NAME yue2-c-api-test COMMAND yue2-c-api-test)

        add_executable(yue2-c-api-v1-contract-test tests/c_api_v1_contract.c)
        target_link_libraries(yue2-c-api-v1-contract-test PRIVATE yue2_shared)
        add_test(NAME yue2-c-api-v1-contract-test COMMAND yue2-c-api-v1-contract-test)

        # Manual real-weight pure-C generation smoke test:
        # yue2-c-generation-test MODEL.gguf VAE.gguf QWEN.TIKTOKEN [DEVICE] [LORA.gguf]
        add_executable(yue2-c-generation-test tests/c_generation_test.c)
        target_link_libraries(yue2-c-generation-test PRIVATE yue2_shared)

        # Manual real-weight pure-C audio-to-score smoke test:
        # yue2-c-transcription-test TRANSCRIPTION.gguf [DEVICE]
        add_executable(yue2-c-transcription-test tests/c_transcription_test.c)
        target_link_libraries(yue2-c-transcription-test PRIVATE yue2_shared)
        if(NOT WIN32)
            target_link_libraries(yue2-c-transcription-test PRIVATE m)
        endif()
    endif()
endif()

# Every yue2 executable runs with UTF-8 as its Windows process code page, so the narrow argv,
# std::filesystem::path(std::string), path::string() and fopen agree with yue2-train-run, which
# already passes paths as UTF-8. A library cannot set this: an app that loads yue2 chooses its own.
if(MSVC)
    get_property(yue2_directory_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(yue2_target IN LISTS yue2_directory_targets)
        get_target_property(yue2_target_type ${yue2_target} TYPE)
        if(yue2_target_type STREQUAL "EXECUTABLE")
            target_sources(${yue2_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8-code-page.manifest)
        endif()
    endforeach()
endif()
