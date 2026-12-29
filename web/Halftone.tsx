import { animate } from "animejs";
import { useEffect, useRef } from "react";

const stops = [
  [0, 0, 0],
  [0, 74, 107],
  [0, 99, 142],
  [140, 185, 204],
  [191, 216, 227],
  [255, 255, 255],
];
function ink(t: number) {
  const u = Math.max(0, Math.min(4.999, t * 5)),
    i = Math.floor(u);
  return (
    "rgb(" +
    stops[i]
      .map((v, k) => Math.round(v + (stops[i + 1][k] - v) * (u - i)))
      .join(",") +
    ")"
  );
}

// Cache quantized circular stamps. The animation moves a single light phase,
// rather than creating an animation or a DOM node for each grid point.
export function Halftone({ still }: { still: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = ref.current!,
      ctx = canvas.getContext("2d");
    if (!ctx) return;
    const parent = canvas.parentElement!;
    let width = 0,
      height = 0,
      spacing = 8;
    let points: { x: number; y: number; power: number; offset: number }[] = [];
    let stamps: HTMLCanvasElement[] = [];
    const cursor = { x: 0, y: 0, strength: 0, target: 0 };
    const phase = { angle: 0 };
    function render() {
      if (!ctx || !width) return;
      cursor.strength += (cursor.target - cursor.strength) * 0.22;
      ctx.clearRect(0, 0, width, height);
      const size = spacing * 1.4;
      for (const p of points) {
        const dx = cursor.x - p.x,
          dy = cursor.y - p.y;
        const influence =
          Math.max(0, 1 - (dx * dx + dy * dy) / 17500) ** 2 * cursor.strength;
        const light =
          p.power * (0.94 + 0.11 * Math.sin(p.offset + phase.angle)) +
          0.26 * influence;
        const shade = Math.min(95, Math.floor(light * 95));
        if (shade < 2) continue;
        ctx.drawImage(
          stamps[shade],
          p.x + dx * 0.17 * influence - size / 2,
          p.y + dy * 0.17 * influence - size / 2,
          size,
          size,
        );
      }
    }
    function resize() {
      width = canvas.clientWidth;
      height = canvas.clientHeight;
      if (!width || !height) return;
      const dpr = Math.min(2, window.devicePixelRatio);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      spacing = Math.max(
        width < 620 ? 6 : 8,
        Math.sqrt((width * height) / 19000),
      );
      stamps = Array.from({ length: 96 }, (_, i) => {
        const stamp = document.createElement("canvas"),
          s = stamp.getContext("2d")!;
        stamp.width = stamp.height = 32;
        s.fillStyle = ink(i / 95);
        s.beginPath();
        s.arc(16, 16, 1.8 + 8.1 * Math.sqrt(i / 95), 0, Math.PI * 2);
        s.fill();
        return stamp;
      });
      points = [];
      for (let y = spacing / 2; y < height; y += spacing) {
        for (let x = spacing / 2; x < width; x += spacing) {
          const u = x / width,
            v = y / height;
          // Two soft folded bands flank a quiet central reading area.
          const g = (a: number, b: number) => Math.exp(-a * a - b * b);
          const bend =
            0.075 * Math.sin(8 * u + 2 * v) + 0.03 * Math.cos(17 * u - 2 * v);
          const a = g(
            (u - 0.86) / 0.35,
            (v - 0.21 - bend - 0.46 * (u - 0.8)) / 0.16,
          );
          const b = g(
            (u - 0.11) / 0.32,
            (v - 0.8 - bend + 0.52 * (u - 0.12)) / 0.2,
          );
          const edge =
            g((u - 1.03) / 0.15, (v - 0.71) / 0.37) +
            g((u + 0.04) / 0.14, (v - 0.28) / 0.36);
          const glow =
            g((u - 0.78) / 0.095, (v - 0.18) / 0.16) +
            g((u - 0.17) / 0.12, (v - 0.81) / 0.14);
          const fade =
            1 -
            0.985 *
              g((u - 0.5) / (width < 620 ? 0.46 : 0.31), (v - 0.5) / 0.37);
          const power =
            (0.055 +
              0.81 * (a + b) +
              0.52 * edge +
              0.53 * glow +
              0.12 * Math.cos(18 * u + 9 * v)) *
            fade;
          points.push({
            x,
            y,
            power: Math.max(0.015, power),
            offset: 7 * u - 5 * v,
          });
        }
      }
      render();
    }
    function move(e: PointerEvent) {
      if (e.pointerType === "touch") return;
      const r = canvas.getBoundingClientRect();
      cursor.x = e.clientX - r.left;
      cursor.y = e.clientY - r.top;
      cursor.target = 1;
    }
    function leave() {
      cursor.target = 0;
    }
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    if (still) return () => ro.disconnect();
    const wave = animate(phase, {
      angle: Math.PI * 2,
      duration: 10500,
      ease: "linear",
      loop: true,
      frameRate: 30,
      onUpdate: render,
    });
    const io = new IntersectionObserver(([entry]) =>
      entry.isIntersecting ? wave.play() : wave.pause(),
    );
    io.observe(canvas);
    parent.addEventListener("pointermove", move);
    parent.addEventListener("pointerleave", leave);
    return () => {
      wave.cancel();
      ro.disconnect();
      io.disconnect();
      parent.removeEventListener("pointermove", move);
      parent.removeEventListener("pointerleave", leave);
    };
  }, [still]);
  return <canvas className="halftone" ref={ref} aria-hidden="true" />;
}
