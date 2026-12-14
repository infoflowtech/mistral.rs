//! Audio input processing with a multimodal model.
//!
//! Run with: `cargo run --release --example audio -p mistralrs`

use std::io::Write;

use anyhow::Result;
use mistralrs::{
    AudioInput, GgufModelBuilder, IsqBits, ModelBuilder, MultimodalMessages,
    MultimodalModelBuilder, TextMessageRole,
};

#[tokio::main]
async fn main() -> Result<()> {
    // let model = MultimodalModelBuilder::new("../hf_models/gemma3n_e4b")
    //     .with_logging()
    //     .build()
    //     .await?;

    // // 1. Load local model and its audio mmproj
    // let model = GgufModelBuilder::new(
    //     r"C:\Users\Andrew\.lmstudio\models\matrixportalx\gemma-3n-E4B-it-Q4_0-GGUF",
    //     vec!["gemma-3n-e4b-it-q4_0.gguf"],
    // )
    // .with_mmproj_files(vec!["gemma-3n-mmproj.gguf".to_string()])
    // .with_chat_template("chat_templates/gemma3n.jinja")
    // .with_logging()
    // .build()
    // .await?;

    // println!("[Step 1] Loading model with ISQ...");

    print!("[Step 1] Loading model into engine... ");
    std::io::stdout().flush().unwrap();

    // let model = ModelBuilder::new(r"C:\Users\Andrew\gemma-3n-E4B-it")
    let model = MultimodalModelBuilder::new(r"C:\Users\Andrew\gemma-3n-E4B-it")
        // .with_auto_isq(IsqBits::Four)
        // .without_paged_attn()
        // .with_force_cpu() // <-- Bypasses CUDA completely
        .without_paged_attn()
        .with_logging()
        .build()
        .await?;
    // println!("[Step 1 OK] Model loaded onto GPU.");

    println!("DONE!");
    std::io::stdout().flush().unwrap();

    // let audio_bytes = std::fs::read("sample_speech.wav")?;

    // 2. Load the local WAV audio file
    // println!("[Step 2] Reading audio bytes from disk...");
    print!("[Step 2] Reading audio file... ");
    std::io::stdout().flush().unwrap();

    let audio_bytes = std::fs::read(r"C:\Users\Andrew\Documents\ai\temp\sample_speech.wav")?;
    // println!("[Step 2 OK] Read {} bytes.", audio_bytes.len());
    println!("DONE ({} bytes)!", audio_bytes.len());
    std::io::stdout().flush().unwrap();

    // println!("[Step 3] Decoding audio with AudioInput...");
    print!("[Step 3] Decoding audio with AudioInput... ");
    std::io::stdout().flush().unwrap();
    let audio = AudioInput::from_bytes(&audio_bytes)?;
    // println!("[Step 3 OK] AudioInput created successfully.");
    println!("DONE!");
    std::io::stdout().flush().unwrap();

    // 3. Create audio prompt
    // println!("[Step 4] Building message payload...");
    print!("[Step 4] Sending chat request to model... ");
    std::io::stdout().flush().unwrap();
    let messages = MultimodalMessages::new().add_audio_message(
        TextMessageRole::User,
        "What is being said?",
        vec![audio],
    );
    // println!("[Step 4 OK] Payload ready.");

    // 4. Run inference
    // println!("[Step 5] Sending request to GPU...");
    let response = model.send_chat_request(messages).await?;
    // println!("[Step 5 OK] Response received!");
    println!("DONE!");
    std::io::stdout().flush().unwrap();

    println!("{}", response.choices[0].message.content.as_ref().unwrap());
    Ok(())
}

/*
 WARN mistralrs_core::pipeline::gguf: Could not load optional GGUF processor asset `processor_config.json` from `google/gemma-3n-E4B`: Could not access `processor_config.json` for `google/gemma-3n-E4B` (revision `main`) on Hugging Face (HTTP 403). Run `mistralrs login` or set `HF_TOKEN` if this is a private or gated repo. No local directory exists at `google/gemma-3n-E4B`, so mistral.rs treated it as a Hugging Face model ID. Details: request error: https://huggingface.co/google/gemma-3n-E4B/resolve/main/processor_config.json: status code 403
2026-11-23T01:52:26.929341Z  WARN mistralrs_core::pipeline::gguf: Could not load optional GGUF processor asset `tokenizer.json` from `google/gemma-3n-E4B`: Could not access `tokenizer.json` for `google/gemma-3n-E4B` (revision `main`) on Hugging Face (HTTP 403). Run `mistralrs login` or set `HF_TOKEN` if this is a private or gated repo. No local directory exists at `google/gemma-3n-E4B`, so mistral.rs treated it as a Hugging Face model ID. Details: request error: https://huggingface.co/google/gemma-3n-E4B/resolve/main/tokenizer.json: status code 403
 WARN mistralrs_core::pipeline::gguf: Could not load optional GGUF processor asset `generation_config.json` from `google/gemma-3n-E4B`: Could not access `generation_config.json` for `google/gemma-3n-E4B` (revision `main`) on Hugging Face (HTTP 403). Run `mistralrs login` or set `HF_TOKEN` if this is a private or gated repo. No local directory exists at `google/gemma-3n-E4B`, so mistral.rs treated it as a Hugging Face model ID. Details: request error: https://huggingface.co/google/gemma-3n-E4B/resolve/main/generation_config.json: status code 403
 INFO mistralrs_core::pipeline::gguf: Using GGUF base-model assets from `google/gemma-3n-E4B`.
 INFO mistralrs_quant::utils::log: DType selected is BF16.
 INFO mistralrs_core::gguf::gguf_tokenizer: GGUF tokenizer model is `llama`, kind: `Unigram`, num tokens: 262400, num special tokens 6670, num added tokens: 0, num merges: 0, num scores: 262400
 INFO mistralrs_core::pipeline::loaders::auto_device_map: Using automatic device mapping parameters: multimodal[max_seq_len: 4096, max_batch_size: 1, max_image_shape: (1024, 1024), max_num_images: 1].
 INFO mistralrs_core::pipeline::loaders::auto_device_map: The following sub-models will not be device mapped and will be loaded on cuda[0]: vision, audio
 INFO mistralrs_quant::utils::log: Model has 35 repeating layers.
 INFO mistralrs_quant::utils::log: Loading model according to the following repeating layer mappings:
 INFO mistralrs_quant::utils::log: Layers 0-34: cuda[0] (24 GB)
 INFO mistralrs_core::pipeline::multimodal: Loading model weights.
 WARN mistralrs_core::pipeline::paths: No chat template source found. No chat template will be used. Only prompts will be accepted, not messages.
 INFO mistralrs_core: mistral.rs version: 0.9.5
 INFO mistralrs_core: git revision: 9554799f6a42cef974c73cf6137df4df6de9d883
 INFO mistralrs_core: Preloaded 755 Candle CUDA PTX functions.
 INFO mistralrs_core: Pipeline input modalities are [📝 Text, 🖼️ Vision, 🔊 Audio]
 INFO mistralrs_core: Pipeline output modalities are [📝 Text]
 INFO mistralrs_core::prefix_cacher: Prefix caching enabled (sequence-level, non-paged attention). Expect higher multi-turn throughput for both text and multimodal.

error: process didn't exit successfully: `target\release\examples\audio.exe` (exit code: 0xc0000005, STATUS_ACCESS_VIOLATION)

*/
