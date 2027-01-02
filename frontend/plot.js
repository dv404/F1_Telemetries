const colors = ["#c2fa52", "#79caff"];
function setup(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth,
    height = canvas.clientHeight;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.lineJoin = ctx.lineCap = "round";
  ctx.font = "11px Menlo, monospace";
  return { ctx, width, height };
}

export function track(points) {
  const canvas = document.querySelector("#map");
  if (!canvas || !points) return;
  const { ctx, width, height } = setup(canvas);
  const lat = (points[0][1] * Math.PI) / 180;
  const projected = points.map(([x, y]) => [x * Math.cos(lat), -y]);
  const bounds = [0, 1].map((i) => {
    const min = Math.min(...projected.map((p) => p[i])),
      max = Math.max(...projected.map((p) => p[i]));
    return { center: (min + max) / 2, size: max - min };
  });
  const scale = Math.min(
    (width - 65) / bounds[0].size,
    (height - 54) / (bounds[1].size * 0.78),
  );
  const screen = projected.map(([x, y]) => [
    width / 2 + (x - bounds[0].center) * scale,
    height / 2 + (y - bounds[1].center) * scale * 0.78,
  ]);
  function path(color, weight, shift) {
    ctx.beginPath();
    for (const [x, y] of screen) ctx.lineTo(x, y + shift);
    ctx.closePath();
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.stroke();
  }
  ctx.shadowBlur = 20;
  ctx.shadowColor = "#000";
  path("#060b08", 16, 10);
  ctx.shadowBlur = 0;
  for (let k = 8; k > 0; k--) path("#3a5032", 13, k);
  path("#0a140b", 12, 0);
  ctx.shadowBlur = 16;
  ctx.shadowColor = "#baff4666";
  path(colors[0], 5, 0);
  ctx.shadowBlur = 0;
  const [x, y] = screen[0];
  ctx.beginPath();
  ctx.arc(x, y, 6, 0, Math.PI * 2);
  ctx.fillStyle = "white";
  ctx.fill();
  ctx.strokeStyle = "#101510";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillText("S/F", x - 10, y < height / 2 ? y - 13 : y + 21);
}

export function plot(canvas, traces, index, unit) {
  const { ctx, width, height } = setup(canvas);
  const left = 39,
    bottom = height - 26,
    span = width - left - 12;
  const end = Math.max(...traces.map((series) => series.at(-1)[0]));
  const max = [0, 360, 100, 100, 8, 16000][index];
  ctx.fillStyle = "#89969c";
  for (let i = 0; i < 5; i++) {
    const y = 10 + ((bottom - 10) * i) / 4;
    ctx.fillText(String((max * (4 - i)) / 4), 0, y + 4);
    ctx.strokeStyle = "#2c3237";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(width - 10, y);
    ctx.stroke();
  }
  for (let i = 0; i < 5; i++)
    ctx.fillText(
      Math.round((i * end) / 4) + "s",
      left + (span * i) / 4 - 12,
      height - 5,
    );
  traces.forEach((samples, i) => {
    ctx.beginPath();
    ctx.lineWidth = 1.8;
    ctx.strokeStyle = colors[i];
    for (const sample of samples)
      ctx.lineTo(
        left + (span * sample[0]) / end,
        bottom - ((bottom - 10) * sample[index]) / max,
      );
    ctx.stroke();
  });
  const output = canvas.nextElementSibling;
  const base = ctx.getImageData(0, 0, canvas.width, canvas.height);
  canvas.onpointermove = (e) => {
    const x = Math.min(
      width - 12,
      Math.max(left, e.clientX - canvas.getBoundingClientRect().left),
    );
    const t = ((x - left) / span) * end;
    ctx.putImageData(base, 0, 0);
    ctx.fillStyle = "#ffffff65";
    ctx.fillRect(x, 8, 1, bottom - 8);
    output.textContent =
      t.toFixed(1) +
      " s   ·   " +
      traces
        .map((samples) => samples.find((p) => p[0] >= t)?.[index] ?? "—")
        .join(" / ") +
      " " +
      unit;
  };
  canvas.onpointerleave = () => {
    ctx.putImageData(base, 0, 0);
    output.textContent = "";
  };
}
