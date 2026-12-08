# build_constraints.py:411-440
class Encoder:
    def __init__(self, path: Path, w: int, h: int, fps: str, enc: list[str], vf: str | None, logf: Path):
        cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-framerate", fps, "-i", "-"]
        if vf:
            cmd += ["-vf", vf, "-fps_mode", "passthrough"]
        cmd += enc + ["-an", "-movflags", "+faststart", "-f", "mp4", str(path)]
        self.path, self.log = path, open(logf, "w")
        self.size = (w, h)
        self.enc_args = enc
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.log)
        self.error: BaseException | None = None

    def write(self, frame: np.ndarray) -> None:
        if self.error:
            return
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BaseException as e:  # broken pipe: keep the other outputs going
            self.error = e

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except BaseException as e:
            self.error = self.error or e
        rc = self.proc.wait()
        self.log.close()
        if rc != 0 and not self.error:
            self.error = RuntimeError(f"ffmpeg exit {rc}, see {self.log.name}")
