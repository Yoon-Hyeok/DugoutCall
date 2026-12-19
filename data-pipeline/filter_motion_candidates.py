import csv
import html
import json
import re
import unicodedata
from collections import Counter
from search_motion_videos import OUT, TARGETS

ALIASES = {660271:["Ohtani","Otani","오타니","大谷翔平"],592450:["Aaron Judge","애런 저지"],
665742:["Juan Soto","후안 소토"],808967:["Yamamoto","야마모토","山本由伸"],
694973:["Paul Skenes","폴 스킨스"],669373:["Tarik Skubal","타릭 스쿠발"]}

def normalize(s):
    return unicodedata.normalize("NFKC",html.unescape(s or "")).casefold()

def contains(s, term):
    t = normalize(term)
    return bool(re.search(r"(?<![a-z0-9])"+re.escape(t)+r"(?![a-z0-9])",s))

def evaluate(row, player):
    title = normalize(row.get("title",""))
    aliases = [player["name"]] + player.get("aliases",[]) + ALIASES.get(int(player["player_id"]),[])
    name = any(contains(title,x) for x in aliases)
    terms = (["swing","hitting","batting","home run","homer","hr","타격","스윙","打撃"]
             if row["kind"]=="hitting" else ["pitching","pitch","bullpen","delivery","투구","불펜","投球"])
    action = any(contains(title,x) for x in terms)
    side = any(contains(title,x) for x in ["side view","side angle","first base","third base","1st base","3rd base","측면"])
    slow = any(contains(title,x) for x in ["slow motion","slow-mo","slow mo","high speed"])
    practice = any(contains(title,x) for x in ["practice","bullpen","mechanics","training"])
    game = any(contains(title,x) for x in ["mlb the show","gameplay","ps5share","video game"])
    news = any(contains(title,x) for x in ["interview","recap","contract","injury","press conference"])
    score = max(0,35*name+20*action+20*side+10*slow+10*practice+5*(row.get("definition")=="hd")-50*game-30*news-15*("highlights" in title))
    status = "low_relevance" if game or not name else "priority_review" if action and side and score>=70 else "manual_review"
    return dict(relevance_score=score,relevance_status=status,name_hint=int(name),action_hint=int(action),side_hint=int(side))

def main():
    players = {str(p["player_id"]):p for p in json.loads(TARGETS.read_text())}
    with OUT.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames
        rows=list(reader)
    for row in rows:
        player=players.get(row["player_id"])
        row.update(evaluate(row,player) if player else dict(relevance_score=0,relevance_status="unknown_target",name_hint=0,action_hint=0,side_hint=0))
    dest=OUT.with_name("ranked-candidates.csv")
    fields=list(dict.fromkeys(fields+["relevance_score","relevance_status","name_hint","action_hint","side_hint"]))
    with dest.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows,key=lambda r:-int(r["relevance_score"])))
    print(dict(Counter(r["relevance_status"] for r in rows)))
    print(dest)
    print("Title-based hints only; identity, camera angle and rights require verification.")

if __name__=="__main__":
    main()
