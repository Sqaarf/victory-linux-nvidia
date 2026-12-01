//! Translates one shader container file for an NVIDIA host (waves of 32) and writes the
//! host DXIL: `dump_dxil FILE OUT` (for offline checks: dxv, dxil-spirv, register counts).
fn main() {
    victory_shader::emit::set_host_max_wave(32);
    let mut args = std::env::args().skip(1);
    let (path, out) = (args.next().expect("FILE"), args.next().expect("OUT"));
    let bytes = std::fs::read(&path).expect("read");
    match victory_shader::emit::translate(&bytes) {
        Ok(host) => std::fs::write(&out, &host.dxil).expect("write"),
        Err(e) => {
            eprintln!("{path}: {e}");
            std::process::exit(1);
        }
    }
}
