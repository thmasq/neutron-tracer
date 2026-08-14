mod comptime;

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=comptime");

    comptime::generate_shader();

    let out_dir = env::var_os("OUT_DIR").unwrap();
    let shader_dir = Path::new("shaders");

    println!("cargo:rerun-if-changed=shaders");

    if !shader_dir.exists() {
        println!("cargo:warning=Shaders directory not found, skipping shader compilation.");
        return;
    }

    for entry in fs::read_dir(shader_dir).expect("Failed to read shaders directory") {
        let entry = entry.expect("Failed to read directory entry");
        let path = entry.path();

        if let Some(ext) = path.extension()
            && ext == "comp"
        {
            let file_name = path.file_name().unwrap();
            let out_path = Path::new(&out_dir).join(file_name).with_extension("spv");

            let status = Command::new("glslc")
                .arg("-O")
    			.arg(&path)
    			.arg("-o")
    			.arg(&out_path)
    			.status()
    			.expect("Failed to execute glslc. Make sure the Vulkan SDK (glslc) is installed and in your PATH!");

            assert!(
                status.success(),
                "Failed to compile shader: {}",
                path.display()
            );
        }
    }
}
