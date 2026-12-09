// MLB 세이브 규정(9.19)에 따른 "세이브 상황" 판정. 마무리 투수는 이 상황에서만 교체 후보로 추천한다.
// 세이브 요건: (a) 승리투수가 아니고 (b) 팀이 이긴 경기를 마무리하며 (c) 0⅓이닝 이상 던지고 다음 중 하나를 만족
//   (1) 3점 이하 리드에서 올라와 최소 1이닝 투구, (2) 올라온 시점에 주자·타자·다음 타자가 모두 득점하면 동점이 되는 상황, (3) 최소 3이닝 투구.
// 등판 시점에 알 수 있는 것은 점수차와 주자뿐이므로: 리드 중이면서 (1) 리드 3점 이하이거나 (2) 동점 가능 주자가 있는 경우를 세이브 상황으로 본다.
// (a)(b)와 (1)의 1이닝, (3)의 3이닝은 경기가 끝나야 알 수 있어 판정하지 않는다.
export function saveSituation({ scoreUs, scoreThem, first, second, third }) {
  const lead = scoreUs - scoreThem;
  if (!(lead >= 1)) return false;                 // 리드 중이 아니면(동점·뒤짐) 세이브 상황이 아님
  if (lead <= 3) return true;                     // (1) 3점 이하 리드
  const runners = (first ? 1 : 0) + (second ? 1 : 0) + (third ? 1 : 0);
  return lead <= runners + 2;                     // (2) 주자 + 타자 + 다음 타자가 모두 득점하면 동점 이하
}
