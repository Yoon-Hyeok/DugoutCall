// 투구 위치 히트맵: 투구 좌표 표본(0.1피트 정수 [x, z, x, z, …])에서 가우시안 밀도(대역폭 0.25피트)를 계산해 단계(0 = 없음, 1~6)로 나눈다.
// Savant 구종 카드와 같은 방식(밀도 윤곽)이지만 표본이 구종당 최대 120구라 윤곽이 더 뭉툭하다.
export const HEAT = { X0: -2.2, X1: 2.2, Z0: -0.2, Z1: 4.6, CELL: 0.04, BW: 0.25 };
const HEAT_LEVELS = [0.08, 0.2, 0.35, 0.5, 0.68, 0.85];   // 최대 밀도 대비 비율로 나눈 단계 경계

export function densityLevels(p, bw = HEAT.BW) {
  const { X0, X1, Z0, Z1, CELL } = HEAT;
  const w = Math.round((X1 - X0) / CELL), h = Math.round((Z1 - Z0) / CELL);
  const dens = new Float64Array(w * h);
  const r = Math.ceil((3 * bw) / CELL), inv = 1 / (2 * bw * bw);
  for (let i = 0; i + 1 < p.length; i += 2) {
    const x = p[i] / 10, z = p[i + 1] / 10;
    const cx = Math.floor((x - X0) / CELL), cy = Math.floor((Z1 - z) / CELL);
    for (let yy = Math.max(0, cy - r); yy <= Math.min(h - 1, cy + r); yy++) {
      const dz = Z1 - (yy + 0.5) * CELL - z;
      for (let xx = Math.max(0, cx - r); xx <= Math.min(w - 1, cx + r); xx++) {
        const dx = X0 + (xx + 0.5) * CELL - x;
        dens[yy * w + xx] += Math.exp(-(dx * dx + dz * dz) * inv);
      }
    }
  }
  let max = 0;
  for (let i = 0; i < dens.length; i++) if (dens[i] > max) max = dens[i];
  const levels = new Uint8Array(w * h);
  if (max > 0) for (let i = 0; i < dens.length; i++) {
    const v = dens[i] / max;
    let l = 0;
    while (l < HEAT_LEVELS.length && v >= HEAT_LEVELS[l]) l++;
    levels[i] = l;
  }
  return { w, h, levels };
}
