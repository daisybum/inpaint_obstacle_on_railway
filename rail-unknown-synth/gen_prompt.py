#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
자동 생성 규칙
- 전부 소문자, 공백/기호 없음 (a~z)
- 한 단어: 예) apple, railbolt, rockcore
- 범주: 자연물/동물/식품/도구/가전/탈것/건자재/용기/가구/악기/스포츠용품/지형지물/날씨 등
- 사람/직함/정치/종교/이념, 노골적 무기/폭발물 등은 제외(일반 공구는 허용)
- 길이 3~16자
- 중복 제거, 고정 시드로 재현 가능
사용법
    python scripts/gen_prompts.py --out data/prompts.txt --n 6000 --seed 42
"""

import argparse, random, re
from typing import Iterable, Set, List

# 1) 안전한 루트 단어(실물/객체 위주) — 필요 최소만 넣고, 조합으로 6000 채움
ROOTS = sorted(set("""
apple banana orange lemon lime mango peach pear plum cherry berry melon
grape fig date olive cocoa coffee tea rice wheat barley oat corn bean pea lentil
bread bagel donut muffin waffle pancake pizza burger sandwich taco sushi ramen
milk yogurt cheese butter cream honey sugar salt vinegar oil sauce ketchup mustard
bottle cup mug glass plate bowl fork spoon knife straw lid cap jar can tub box crate
bag sack pouch wallet purse backpack suitcase trunk carton barrel keg bucket basket bin
chair table desk bench stool shelf cabinet drawer wardrobe sofa bed mattress pillow blanket
lamp light bulb torch lantern candle flashlight battery magnet wire cable pipe hose chain rope
hammer mallet axe chisel saw wrench spanner plier drill driver bit screw bolt nut nail rivet pin clamp vise
shovel spade trowel rake hoe pick mattock broom brush mop squeegee sponge
phone tablet laptop monitor keyboard mouse printer camera scanner speaker microphone
radio router modem switch hub server sensor motor engine turbine pump valve filter
wheel tire rim hub brake gear lever pedal spring hinge latch lock key switch button knob dial handle
car bus truck van taxi jeep pickup bicycle tricycle scooter motorcycle subway tram train monorail trolley
ship boat yacht canoe kayak ferry sailboat submarine hovercraft airplane jet glider helicopter drone rocket
rail track sleeper ballast platform station tunnel bridge overpass underpass viaduct crossing signal
road street lane alley highway freeway ramp bridgehead guardrail crosswalk sidewalk curb
stone rock pebble gravel sand clay soil mud dust ash coal charcoal ore metal steel iron copper bronze brass silver gold platinum
quartz granite marble slate limestone jade amber pearl coral shell bone ivory leather rubber resin plastic nylon acrylic vinyl
paper cardboard fabric cloth textile cotton linen wool silk hemp jute felt denim canvas cork wood timber plank board plywood
tree pine oak maple birch cedar bamboo palm spruce fir juniper willow poplar leaf needle bark root branch twig cone flower
rose tulip lily daisy lotus orchid sunflower dandelion cactus aloe moss fern lichen
mushroom algae seaweed kelp nori kombu wakame
river stream brook creek canal ditch trench pond lake lagoon bay gulf cove inlet harbor port dock pier jetty marina
ocean sea shore beach coast cliff dune reef island islet peninsula cape delta fjord glacier iceberg volcano crater geyser spring
mountain hill ridge peak summit valley canyon gorge cave cavern grotto desert tundra steppe savanna prairie meadow field plain plateau
cloud fog mist haze storm thunder lightning rainbow rain drizzle shower snowfall blizzard hail sleet frost dew ice
sun moon star comet meteor planet galaxy nebula aurora shadow
ball cube cone sphere cylinder prism pyramid ring disk plate rod bar beam slab tile brick block tile shingle
paint brush roller sponge scraper spatula trowel
helmet hat cap glove mitten boot shoe sock belt buckle scarf mask visor goggle
shirt jacket coat vest pants jeans skirt dress hoodie sweater
walletcase phonecase watch strap band bracelet necklace earring pendant
door window wall floor ceiling roof tile shingle beam truss frame panel
cement mortar grout plaster putty sealant epoxy
kettle pot pan wok skillet saucepan tray sieve strainer colander ladle whisk peeler grater slicer grinder
fridge freezer oven stove toaster microwave blender mixer juicer kettle ricecooker airfryer purifier humidifier dehumidifier fan heater
soap shampoo conditioner lotion sponge towel tissue napkin wipe
chalk charcoal crayon pencil pen marker eraser ruler compass protractor clip stapler binder folder notebook paper
violin viola cello bass guitar ukulele banjo lute harp piano organ accordion harmonica trumpet trombone tuba horn flute recorder clarinet oboe bassoon saxophone
drum snare tom cymbal gong triangle maracas tambourine xylophone marimba vibraphone glockenspiel
ball bat racket club stick puck dart disc shuttle hoop net goal helmet pad glove
helmetlight headlamp tailight reflector beacon flasher strobe
brickwork pipework framework woodwork metalwork stonework glassware cookware bakeware tableware
railcar railgate railpost railbolt railpad railsign railbox railcase
trackbed trackbar trackpad tracklamp trackpost trackbolt trackjoint
boltcap nutcap pipecap endcap dustcap wheelcap hubcap
""".split()))

# 2) 조합용 접두/접미(안전한 물성·기능 위주)
PREFIXES = """
micro mini nano eco bio hydro pyro geo aero photo electro thermo auto robo turbo ultra hyper mega giga
rail track road stone wood metal water fire wind sun moon star sky cloud dust
""".split()

SUFFIXES = """
box case kit set pad pack bag bar rod ring disk core chip bot cam pod hub pit bed line side base
lock cap plug jack port pipe gear tool unit link frame plate block tile mesh net wrap band strap clamp clip
light lamp beam glow flare spark lens scope view scan print cast mold forge press mill lathe
craft cart car boat ship jet copter drone rover rider walker crawler roller slider
ware work goods stuff thing
""".split()

# 3) 필터링(문자/길이/블랙리스트)
RE_WORD = re.compile(r"^[a-z]{3,16}$")
BLACKLIST = set("""
terror bomb grenade mine gun pistol rifle shotgun missile war nuke nuclear cocaine heroin meth
sex porn slave suicide murder kill blood gore corpse
president minister senator party nazi jihad isis taliban
human person people man woman boy girl baby infant adult elder
""".split())

def normalize(words: Iterable[str]) -> List[str]:
    out = []
    for w in words:
        w = w.strip().lower()
        if not RE_WORD.match(w): 
            continue
        if w in BLACKLIST:
            continue
        out.append(w)
    return out

ROOTS_N = normalize(ROOTS)
PREFIXES_N = normalize(PREFIXES)
SUFFIXES_N = normalize(SUFFIXES)

def synthesize(root: str, rnd: random.Random) -> str:
    mode = rnd.choice([0,1,2,3])  # root / pre+root / root+suffix / pre+root+suffix
    if mode == 0:
        return root
    if mode == 1 and PREFIXES_N:
        pre = rnd.choice(PREFIXES_N)
        return pre + root
    if mode == 2 and SUFFIXES_N:
        suf = rnd.choice(SUFFIXES_N)
        return root + suf
    if PREFIXES_N and SUFFIXES_N:
        pre = rnd.choice(PREFIXES_N)
        suf = rnd.choice(SUFFIXES_N)
        return pre + root + suf
    return root

def generate(n: int, seed: int = 42) -> List[str]:
    rnd = random.Random(seed)
    bag: Set[str] = set()

    # 1차: 루트 그대로 랜덤 셔플
    roots = ROOTS_N[:]
    rnd.shuffle(roots)
    for w in roots:
        if len(bag) >= n: break
        bag.add(w)

    # 2차: 조합 생성으로 채우기
    roots_cycle = roots if roots else ['object']
    i = 0
    while len(bag) < n and i < n * 50:  # 넉넉한 시도
        r = rnd.choice(roots_cycle)
        w = synthesize(r, rnd)
        if RE_WORD.match(w) and (w not in BLACKLIST) and (3 <= len(w) <= 16):
            bag.add(w)
        i += 1

    # 3차: 그래도 모자라면 안전한 패턴으로 채우기
    j = 0
    while len(bag) < n:
        base = f"obj{j}"
        # 숫자 포함은 제외 규칙이므로 알파벳만으로 변환
        base = "obj" + ("x" * (j % 5))
        w = base
        if RE_WORD.match(w) and w not in bag:
            bag.add(w)
        j += 1

    out = sorted(bag)  # 정렬(원하면 랜덤 유지 옵션도 가능)
    # 한 줄에 하나씩
    return out[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="data/prompts.txt")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    prompts = generate(args.n, args.seed)

    # 최종 저장
    with open(args.out, "w", encoding="utf-8") as f:
        for w in prompts:
            f.write(w + "\n")

    # 간단 검증 출력
    print(f"[ok] saved {len(prompts)} prompts -> {args.out}")
    # 샘플 10개 미리보기
    print("sample:", ", ".join(prompts[:10]))

if __name__ == "__main__":
    main()
