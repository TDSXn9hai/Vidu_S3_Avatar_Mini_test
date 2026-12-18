#!/usr/bin/env python3
"""Build compact A-E avatar prompt timelines without touching originals."""
from __future__ import annotations
import json
from pathlib import Path
BASE = Path(__file__).resolve().parents[1]

def prompt(mm, style, static, retention, overview, dynamic, overlays=None):
    overlays = overlays or "No subtitles, watermarks, or graphic overlays."
    return "\n".join([
        "# Multimodal Input Description", mm, "",
        "# Visual Style", style, "",
        "# Static Description", static, "",
        "# Retention Analysis", retention, "",
        "# Shot Overview", overview, "",
        "# Dynamic Description", dynamic, "",
        "# Frame Overlays", overlays,
    ])


A_STYLE = (
    "Clean realistic educational livestream; warm three-point lighting, shallow depth of field, "
    "calm professional tone."
)
A_STATIC = (
    "<Subject1>: A young Chinese woman with black hair in a loose high bun, fair skin, dark brows, "
    "muted rose lips; black tailored blazer over an open-collar white shirt, gold necklace, earrings, "
    "ring and watch, patterned pocket square.\n"
    '<Scene1>: A warm study behind a wooden desk. Screen-left: pleated beige lamp, low bookshelf, '
    'books, plant, framed print "MATISSE"/"bernard". Screen-right: dark display with white Chinese '
    'text "知识分享", "认知提升", "思维拓展", "自我成长", "持续学习", '
    '"学习的本质 是让自己拥有选择权". Desk foreground: open notebook and black pen.'
)
A_OVERLAY = (
    "No subtitles, watermarks or overlays; the white Chinese text on the physical display stays unchanged."
)
A = [
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> gives a warm seated greeting with one small nod while speaking.",
        "At 0.0-5.0 seconds, the camera holds a fixed eye-level medium close-up of <Subject1> in "
        "<Scene1>, crown to upper chest. She sits upright facing the lens, hands clasped below frame. "
        "Her lips and jaw move in continuous speech shapes. At 0.6 seconds she gives one slow nod and "
        "settles; her clasped hands lift slightly and return. At 2.9 seconds her lips close briefly, "
        "then resume speaking at 3.4 seconds with a small nod. She blinks naturally around 4.2 seconds.",
        A_OVERLAY,
    ),
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> lifts her brows, gives one open-palm presenting gesture and keeps speaking.",
        "At 0.0-5.0 seconds, the camera keeps the same fixed medium close-up on <Subject1> in <Scene1>. "
        "She eases her head level and continues speaking. At 0.9 seconds her lips pause briefly, then "
        "resume at 1.4 seconds. At 1.5 seconds she lifts her brows, leans slightly forward and raises "
        "her right hand from below frame, opening it palm-up at chest height in a small presenting "
        "gesture before lowering it out of view. Her left hand stays clasped. At 4.9 seconds her lips "
        "close and rest.",
        A_OVERLAY,
    ),
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> makes one compact index-finger counting gesture while speaking.",
        "At 0.0-5.0 seconds, the fixed eye-level medium close-up continues on <Subject1> in <Scene1>. "
        "Her lips start closed, then at 0.4 seconds she resumes steady speech. At 1.2 seconds her right "
        "hand rises from below frame, index finger extended upward and other fingers folded, holding "
        "near chest height clear of her face. She holds briefly, then folds the finger and lowers the "
        "arm by 3.0 seconds. Her head tilts slightly with curiosity and her left hand stays clasped. "
        "Her lips close at 4.0 seconds and part again at 4.5 seconds.",
        A_OVERLAY,
    ),
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> tilts her head and repeats a compact counting gesture while speaking.",
        "At 0.0-5.0 seconds, the locked medium close-up holds <Subject1> in <Scene1>, crown to upper "
        "chest. She is already speaking fluidly. At 0.8 seconds her head tilts toward screen-right and "
        "her brows draw slightly together. At 1.1 seconds her right hand rises with one index finger "
        "at chest height; it gives a small emphasis dip and folds away by 2.4 seconds. Her lips pause "
        "closed at 2.8 seconds and resume at 3.3 seconds. She keeps the slight head tilt, left hand "
        "clasped, and begins leveling her head at 4.6 seconds.",
        A_OVERLAY,
    ),
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> opens both palms in a small welcoming gesture and returns to rest.",
        "At 0.0-5.0 seconds, the camera remains fixed in the same eye-level medium close-up of "
        "<Subject1> in <Scene1>. She faces the lens and speaks with a relaxed jaw. At 0.9 seconds both "
        "hands rise from below frame and open outward at chest height, palms slightly up and fingers "
        "spread, staying below her chin and clear of her face. Her hands fold and lower by 2.4 "
        "seconds, with a brief closed-lip pause. At 2.5 seconds she resumes speaking with a small nod "
        "and her clasped hands return below the desk line.",
        A_OVERLAY,
    ),
    prompt(
        "None", A_STYLE, A_STATIC, "None",
        "In <Scene1>, <Subject1> softens into a warm closing smile and finishes with closed lips.",
        "At 0.0-5.0 seconds, the fixed eye-level medium close-up continues on <Subject1> in <Scene1>. "
        "She speaks smoothly, then at 1.2 seconds closes her lips briefly and eases her shoulders back "
        "into the chair. At 1.7 seconds she resumes with one gentle nod. From 3.0 seconds a warm "
        "closing smile builds as her clasped hands relax. At 4.5 seconds her lips settle closed in a "
        "calm smile, and she holds that composed expression through the final frame.",
        A_OVERLAY,
    ),
]


B_SUBJECT = (
    "<Subject1>: A young East Asian woman with black hair in a high textured bun, fair skin, dark "
    "almond eyes, coral lips, pearl studs; black peaked-lapel blazer over an open-collar white shirt, "
    "champagne patterned pocket square, silver wristwatch, black trousers."
)
B_FULL_SUBJECT = B_SUBJECT[:-1] + ", and black low-heeled pumps."
B_ROOM_TAIL = (
    " Desk foreground: open cream-page notebook and black pen. Screen-left behind her: cream lamp, "
    "small plant, stacked books, framed landscape print. Screen-right: tall bookshelf, books, bronze "
    "vase, trailing plant. Black office chair behind her."
)
B_STATIC_HALF = (
    B_SUBJECT + "\n<Scene1>: A warm study with a dark walnut desk; black office chair behind her."
    + B_ROOM_TAIL
)
B_STATIC_FULL = (
    B_FULL_SUBJECT + "\n<Scene1>: A warm study in full vertical view with dark wood floor; "
    "dark walnut desk at screen-left." + B_ROOM_TAIL
)
B_OVERLAY = "No subtitles, watermarks, or graphic overlays."
B = [
    prompt(
        "None",
        "Realistic live-action vertical portrait; warm indoor lamplight, shallow depth of field, calm tone.",
        B_STATIC_HALF, "None",
        "In <Scene1>, <Subject1> sits behind the desk with clasped hands, speaking to the camera.",
        "At 0.0-5.0 seconds, the camera holds a steady eye-level semi-medium shot of <Subject1> in "
        "<Scene1>, crown to below the waist with desk edge and notebook at frame bottom. She sits "
        "upright, hands clasped on the desk, speaking with fluid mouth and jaw motion and giving small "
        "nods. Her eyes stay on the lens. Around 4.0 seconds she finishes and eases into a relaxed "
        "closed smile, shoulders lifting in a small breath.",
        B_OVERLAY,
    ),
    prompt(
        "None",
        "Realistic live-action vertical portrait; warm indoor lamplight, slowly widening view, natural pace.",
        B_STATIC_HALF, "None",
        "In <Scene1>, <Subject1> pushes her chair back and begins to rise as the camera widens.",
        "At 0.0-5.0 seconds, the camera begins a slow pull-back and slight downward tilt, widening to "
        "include her thighs, desk edge and office chair in <Scene1>. <Subject1> finishes speaking, "
        "releases her clasped hands and plants both palms on the desk. She leans forward and pushes "
        "back; the chair rolls away while her hips move back and knees enter frame. At 3.7 seconds "
        "she lifts her chin, moves her hands to the armrests and straightens. She speaks again with "
        "smooth lips and jaw, eyes on the lens.",
        B_OVERLAY,
    ),
    prompt(
        "None",
        "Realistic live-action vertical full-length video; warm lamplight, continuous camera retreat.",
        B_STATIC_FULL, "None",
        "In <Scene1>, <Subject1> finishes standing as the camera reaches a full-length view, silent.",
        "At 0.0-4.0 seconds, the camera completes its continuous pull-back and downward tilt to a "
        "full-length view of <Subject1> in <Scene1>, including her shoes and floor. She rises from "
        "the chair, straightens her knees and torso, and steps once to screen-left clear of the "
        "chair. Her blazer settles over her waist. At full height she rolls her shoulders back, lets "
        "both arms hang relaxed and lifts her chin toward the lens. Her lips remain gently closed "
        "while silent, and her chest rises once in a settling breath.",
        B_OVERLAY,
    ),
    prompt(
        "None",
        "Realistic live-action vertical full-length video; warm even lamplight, stable wide framing.",
        B_STATIC_FULL, "None",
        "In <Scene1>, <Subject1> speaks, raises both arms to shoulder height and begins a gentle sway.",
        "At 0.0-5.0 seconds, the full-length vertical framing continues on <Subject1> in <Scene1>, "
        "shoes and floor visible. She speaks and lifts both arms outward until her elbows are near "
        "shoulder height and open palms face down in front of her chest. She begins a gentle "
        "side-to-side sway, hips and knees shifting with the raised arms following in a shallow arc "
        "clear of her face. Her head follows slightly after her hips. Around 3.0 seconds she finishes "
        "speaking; her lips settle closed while the sway continues.",
        B_OVERLAY,
    ),
    prompt(
        "None",
        "Realistic live-action vertical full-length video; warm lamplight, fixed wide framing, cheerful tone.",
        B_STATIC_FULL, "None",
        "In <Scene1>, <Subject1> dances with both arms overhead and hips swaying while speaking.",
        "At 0.0-5.0 seconds, the full-length camera holds <Subject1> in <Scene1> from raised hands to "
        "shoes. She extends both arms overhead, elbows slightly bent and palms facing, as her hips "
        "swing in a wider arc and weight shifts from foot to foot, lifting the unweighted heel "
        "slightly. Her ribcage counters the swing so her head stays fairly level. She smiles and "
        "speaks with smooth mouth movement; around 3.1-4.2 seconds her lips rest closed in a smile, "
        "then resume for the next phrase.",
        B_OVERLAY,
    ),
    prompt(
        "None",
        "Realistic live-action vertical full-length video; warm lamplight, stable wide framing, warm tone.",
        B_STATIC_FULL, "None",
        "In <Scene1>, <Subject1> slows her dance, lowers her arms and ends in a still closed-lip smile.",
        "At 0.0-6.0 seconds, the full-length vertical framing continues on <Subject1> in <Scene1>, "
        "shoes and floor visible. She is mid-speech with arms still overhead, then lowers both arms "
        "and lets her sway shrink. Her hips settle, lifted heel returns to the floor and shoulders "
        "relax. Around 1.6 seconds her lips close briefly, reopening at 2.7 seconds. From 4.9 seconds "
        "the movement fades: hips center, arms lower to her sides and shoulders square to the lens. "
        "She holds still with a relaxed closed-lip smile.",
        B_OVERLAY,
    ),
]


C_STYLE = (
    "Realistic live-action vertical short; soft warm indoor light, cool blue shelf accent, "
    "shallow depth of field, calm intimate tone."
)
C_PERSON = (
    "<Subject1>: A young East Asian man in his early twenties, tousled black hair, dark brown eyes, "
    "faint smile; navy pullover hoodie with kangaroo pocket and white-tipped drawstrings over a "
    "white crew-neck T-shirt, silver watch with black strap on left wrist."
)
C_SCENE = (
    "<Scene1>: A vertical home-office desk scene. <Subject1> sits in a black mesh chair behind a "
    "wooden desk. Open silver laptop at lower right; small plant far left beside a round cork coaster. "
    "Behind: dark shelving at screen-left with books, warm dome lamp, black headphones, glass ornament, "
    "trailing plants and a cool blue LED strip; screen-right large monitor with blue abstract wallpaper "
    "and a floor plant beside it."
)
C_STATIC_BASE = (
    C_PERSON + "\n"
    "<Subject2>: A white ceramic mug with matte glaze, slightly flared rim and one curved handle, "
    "with cork coaster on the desk at lower left.\n" + C_SCENE
)
C_STATIC_LIFT = (
    C_PERSON + "\n"
    "<Subject2>: A white ceramic mug with matte glaze, slightly flared rim and curved handle, held "
    "upright at chest height in <Subject1>'s right hand.\n"
    "<Scene1>: A vertical home-office desk scene. <Subject1> sits in a black mesh chair behind a "
    "wooden desk. The cork coaster at lower left is empty; small plant far left, open silver laptop "
    "lower right. Behind: dark shelving at screen-left with books, warm dome lamp, black headphones, "
    "glass ornament, trailing plants and a cool blue LED strip; screen-right large monitor with blue "
    "abstract wallpaper and a floor plant."
)
C_OVERLAY = "No subtitles, watermarks, or graphic overlays."
C = [
    prompt(
        "None", C_STYLE, C_STATIC_BASE, "None",
        "In <Scene1>, <Subject1> speaks with clasped hands while <Subject2> stays untouched on its coaster.",
        "At 0.0-5.0 seconds, a fixed eye-level medium shot frames <Subject1> in <Scene1>. He sits "
        "facing the lens with clasped hands on the desk, gives one small nod, and speaks naturally "
        "from the start until 2.2 seconds. His lips pause closed for about half a second, then resume "
        "at 2.9 seconds. <Subject2>, the coaster, laptop and plant stay untouched and fixed; no second "
        "cup appears.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_BASE, "None",
        "In <Scene1>, <Subject1> lifts <Subject2> from its coaster to chest height while silent.",
        "At 0.0-4.0 seconds, the same eye-level medium shot continues in <Scene1>. <Subject1> finishes "
        "a phrase, then closes his lips by about 0.5 seconds. At 0.4 seconds he separates his clasped "
        "hands; his right hand reaches toward <Subject2> at 1.2 seconds and grips the curved handle, "
        "thumb bracing the near side. At 2.0 seconds he lifts the mug off the cork coaster and brings "
        "it to chest height, leaving the coaster flat on the desk. At 2.6 seconds he resumes speaking.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_LIFT, "None",
        "In <Scene1>, <Subject1> raises <Subject2> to his lips, takes a sip, then lowers it and speaks.",
        "At 0.0-5.0 seconds, the camera stays in the same eye-level medium shot of <Subject1> in "
        "<Scene1> with <Subject2> already in his right hand at chest height. He speaks briefly while "
        "raising the mug until its rim meets his lips at about 1.0 second. His head tips slightly "
        "back as he takes a small sip, then he lowers <Subject2> to chest height at 2.2 seconds. "
        "His lips stay closed until 2.7 seconds, then resume speaking. His left fingertips tap the "
        "desk; the coaster stays empty and no second cup appears.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_LIFT, "None",
        "In <Scene1>, <Subject1> holds <Subject2> at chest height, speaks and gestures lightly.",
        "At 0.0-5.0 seconds, the same eye-level medium shot holds <Subject1> in <Scene1>. <Subject2> "
        "stays upright in his right hand at chest height. He speaks until about 0.8 seconds, closes "
        "his lips briefly, then resumes around 1.5 seconds. While speaking, his left hand lifts from "
        "the desk to waist height and makes a few small open-handed gestures, never crossing in front "
        "of the mug or his mouth. His right arm keeps the mug level; his head tilts slightly with "
        "speech. The handle remains in his grip.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_LIFT, "None",
        "In <Scene1>, <Subject1> speaks and begins raising <Subject2> toward his mouth.",
        "At 0.0-3.5 seconds, the fixed eye-level medium shot continues in <Scene1>. <Subject1> keeps "
        "his lips closed for the first half second, then speaks from about 0.6 seconds. <Subject2> "
        "rests at chest height in his right hand. From 2.2 seconds his right elbow rises and draws "
        "the mug toward his mouth; by 3.0 seconds the rim is level with his mouth but still a hand's "
        "width away. His left hand lowers to rest beside the laptop. The mug stays upright; the "
        "coaster remains empty.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_LIFT, "None",
        "In <Scene1>, <Subject1> takes a second sip from <Subject2>, lowers it and resumes speaking.",
        "At 0.0-3.5 seconds, the same eye-level medium shot holds <Subject1> in <Scene1>. His lips "
        "close from the previous phrase. At 0.2 seconds he brings <Subject2> to his lips and takes "
        "a slower second sip, head tipped slightly back, eyes toward the lens. At 1.1 seconds he "
        "lowers the mug to chest height and levels his head. His lips remain closed until 1.5 "
        "seconds, then he resumes speaking. His left hand rests at the desk edge and taps once. "
        "The mug stays single and never overlaps his hand or cheek.",
        C_OVERLAY,
    ),
    prompt(
        "None", C_STYLE, C_STATIC_BASE, "None",
        "In <Scene1>, <Subject1> returns <Subject2> to its coaster, releases it and speaks.",
        "At 0.0-4.0 seconds, the fixed eye-level medium shot continues in <Scene1>. <Subject1> finishes "
        "a phrase and closes his lips around 0.5 seconds. He lowers <Subject2> smoothly from chest "
        "height and sets its base on the original cork coaster at 1.0 second. After a brief hold he "
        "opens his fingers and withdraws his hand; both hands meet and re-clasp on the desk. From "
        "1.2 seconds he resumes speaking. The mug remains upright and single in its original spot, "
        "and the surrounding objects stay unchanged.",
        C_OVERLAY,
    ),
]


D_STYLE = (
    "Realistic live-action indoor video; warm practical lamplight, soft frontal fill, shallow depth "
    "of field, calm friendly study."
)
D_STATIC = (
    "<Subject1>: A young man in his mid-twenties, short black hair swept back, thin round wire-frame "
    "glasses, slim build; dark navy crew-neck sweater over an open-collar light blue button-down "
    "shirt, silver watch with brown leather strap on left wrist.\n"
    "<Scene1>: A warm study. Polished wooden desk foreground with an open lined notebook, black pen "
    "and closed silver laptop at right edge. Behind: pale-shaded lamp and second plant at screen-left, "
    "tall dark-wood bookshelf, leafy potted plant and small brass globe at screen-right, framed "
    "landscape print on the beige wall."
)
D_OVERLAY = "No subtitles, watermarks, or graphic overlays."
D = [
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> raises his right hand beside his face and waves twice while speaking.",
        "At 0.0-4.5 seconds, a fixed eye-level medium close-up frames <Subject1> in <Scene1> from "
        "above his hair to the desk edge. Starting with his hands clasped on the notebook, he lifts "
        "his right hand to shoulder height beside his face, palm toward the lens, and waves twice "
        "from the wrist. His left hand stays on the desk and the hand never covers his mouth. He "
        "speaks with natural mouth movement, relaxes into closed lips between phrases and smiles "
        "warmly; the raised hand remains beside his face at segment end.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> finishes his wave, lowers the hand, then raises it beside his cheek.",
        "At 0.0-4.5 seconds, the same fixed eye-level medium close-up holds <Subject1> in <Scene1>. "
        "His raised right hand finishes its last wrist tip, then lowers to rest near the notebook "
        "while his lips stay softly closed. He pauses briefly, then bends his elbow and lifts the "
        "hand back beside his right cheek, palm angled toward the lens and fingers loosely together, "
        "clear of his mouth. The hand settles and stays steady. His left hand remains at the desk. "
        "When he speaks again, his lips and jaw move smoothly and his friendly smile shows in his eyes.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> forms an OK sign beside his cheek and holds it while speaking.",
        "At 0.0-4.5 seconds, the fixed eye-level medium close-up continues on <Subject1> in <Scene1>. "
        "His right hand is already beside his cheek. He touches thumb and index fingertip into a "
        "small closed circle and extends the middle, ring and little fingers upward, keeping all "
        "three countable. The OK sign settles at jaw height and holds almost motionless, clear of his "
        "mouth. He speaks with visible jaw movement, then eases into a relaxed closed-lip expression "
        "near the end while keeping the gesture. His left hand rests beside the notebook.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> releases the OK sign and raises a single-handed thumbs-up at chest height.",
        "At 0.0-4.5 seconds, the same fixed eye-level medium close-up holds <Subject1> in <Scene1>. "
        "He opens the thumb and index finger, releasing the OK circle, and lowers his right hand "
        "near the notebook. After a brief closed-lip pause, he lifts the right hand to chest height, "
        "curls the middle, ring and little fingers, and extends only the thumb straight up. The "
        "thumbs-up holds steadily below his chin. He smiles slightly, speaks with smooth mouth and "
        "jaw motion, and gives one small nod without disturbing the raised thumb. His left hand "
        "remains on the desk.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> adds his left hand at 2.75 seconds to make a double thumbs-up.",
        "At 0.0-3.5 seconds, the fixed eye-level medium close-up continues on <Subject1> in <Scene1>. "
        "His right hand already holds a steady thumbs-up at chest height while he speaks with an "
        "encouraging expression. At 2.75 seconds he raises his left hand from the desk to upper "
        "chest and forms a matching thumbs-up. Both thumbs stand upright at the same height, hands "
        "clear of his mouth and below his collar. He holds the double thumbs-up without overlap or "
        "drift, speaks smoothly and smiles confidently behind his glasses.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> releases both thumbs-up signs and forms a two-hand heart at chest level.",
        "At 0.0-4.0 seconds, the same fixed eye-level medium close-up holds <Subject1> in <Scene1>. "
        "Both hands begin in matching thumbs-up signs at upper chest. At 2.3 seconds he opens both "
        "fists and brings his hands together in front of his chest, curving the index fingers inward "
        "and meeting the thumb pads to frame a small rounded heart just below his collar. The heart "
        "holds steady, clear of his mouth. He smiles warmly and continues speaking with smooth mouth "
        "movement while the hands move only with his breathing.",
        D_OVERLAY,
    ),
    prompt(
        "None", D_STYLE, D_STATIC, "None",
        "In <Scene1>, <Subject1> releases the heart, gives a small farewell wave and holds a warm smile.",
        "At 0.0-4.5 seconds, the fixed eye-level medium close-up continues on <Subject1> in <Scene1>. "
        "He holds the two-hand heart briefly, then opens his hands, lowers the left to the desk and "
        "raises the right to shoulder height beside his face, palm toward the lens. He gives a small "
        "warm wave from the wrist, then lets the hand settle beside his cheek, clear of his mouth. "
        "His smile stays broad and his eyes stay on the camera. In the final moments his lips relax "
        "closed while the smile remains; the desk objects stay unchanged.",
        D_OVERLAY,
    ),
]


E_STYLE = (
    "Realistic live-action vertical short in a bright clean laboratory office; cool daylight from a "
    "blinded window, soft fill, shallow depth of field, calm trustworthy tone."
)
E_STATIC_BASE = (
    "<Subject1>: A young East Asian woman with dark hair in a loose high bun, fair skin, arched brows, "
    "warm brown eyes, pearl studs and muted rose lips; crisp white lab coat with notch lapels and one "
    "waist button over an open-collar light blue shirt with pale blue cuffs.\n"
    "<Scene1>: A bright laboratory office. White desk foreground with an open clipboard, printed page "
    "and diagonal black pen; blurred green plant lower-left and pale grey tablet corner lower-right. "
    "Behind: glass cabinet of white, blue and amber bottles plus black microscope at screen-left, "
    "white light strip; tall blinded window, leafy plant and benchtop bottles at screen-right."
)
E_MM = (
    "<Image1>: A cream-white ceramic mug against a white background; matte speckled glaze, warm "
    "beige rim band, tapered straight sides, rounded base and one thick curved handle on its left."
)
E_RET = (
    "<Subject2>: <Image1> fully_preserved — Keep the cream-white speckled glaze, beige rim band, "
    "tapered body and curved handle. The reference's woven coaster, wood table and dark background "
    "do not transfer into <Scene1>."
)
E_SCENE_PART = E_STATIC_BASE.split("\n<Scene1>:")[1]
E_PERSON_PART = E_STATIC_BASE.split("\n<Scene1>")[0]
E_STATIC_MUG_DESK = (
    E_PERSON_PART + "\n"
    "<Subject2>: A cream-white matte speckled mug with beige rim band, tapered sides and curved "
    "handle, standing upright on the desk at her left.\n<Scene1>:" + E_SCENE_PART
)
E_STATIC_MUG_HELD = (
    E_PERSON_PART + "\n"
    "<Subject2>: A cream-white matte speckled mug with beige rim band, tapered sides and curved "
    "handle, carried upright at chest height in her left hand.\n<Scene1>:" + E_SCENE_PART
)
E_OVERLAY = "No subtitles, watermarks, or graphic overlays."
E = [
    prompt(
        "None", E_STYLE, E_STATIC_BASE, "None",
        "In <Scene1>, <Subject1> speaks, glances left and presents the empty tabletop.",
        "At 0.0-5.0 seconds, a fixed eye-level medium shot frames <Subject1> in <Scene1>. She faces "
        "the lens and speaks from the start until about 2.1 seconds, then closes her lips briefly "
        "while glancing toward the empty left side of the desk and blinking once. At 3.0 seconds she "
        "resumes speaking and opens her left palm above the bare tabletop in a small presenting "
        "gesture. The desk holds only the clipboard, page and pen; no cup is visible yet.",
        E_OVERLAY,
    ),
    prompt(
        "None", E_STYLE, E_STATIC_BASE, "None",
        "In <Scene1>, <Subject1> keeps speaking and taps the empty left tabletop twice.",
        "At 0.0-4.5 seconds, the fixed eye-level medium shot continues on <Subject1> in <Scene1>. "
        "Her lips close briefly at 0.3 seconds, then she resumes speaking at 1.2 seconds while "
        "glancing down to the left tabletop. At 2.0 seconds she frees her left hand and taps the "
        "empty laminate twice near the left edge, the second tap around 2.6 seconds. Her fingers "
        "spread over the bare surface, then settle back while she speaks. No cup appears on her left.",
        E_OVERLAY,
    ),
    prompt(
        E_MM, E_STYLE, E_STATIC_MUG_DESK, E_RET,
        "In <Scene1>, <Subject2> appears on the desk at 0.5 seconds; <Subject1> notices and presents it.",
        "At 0.0-3.5 seconds, the fixed eye-level medium shot continues in <Scene1>. <Subject1> speaks "
        "from about 0.2 seconds. At 0.5 seconds <Subject2> appears upright on the empty laminate at "
        "her left, with no hand placing it. At 0.8 seconds she looks down at it and smiles, then "
        "returns her gaze to the lens. At 1.4 seconds she opens her right palm toward the mug before "
        "lowering it. The mug stays crisp, single and still; her lips close around 2.6 seconds.",
        E_OVERLAY,
    ),
    prompt(
        E_MM, E_STYLE, E_STATIC_MUG_DESK, E_RET,
        "In <Scene1>, <Subject1> grips <Subject2>'s handle and lifts it to chest height while speaking.",
        "At 0.0-4.0 seconds, the fixed eye-level medium shot continues on <Subject1> in <Scene1> with "
        "<Subject2> standing at her left. She speaks from about 0.2 seconds. At 0.4 seconds her left "
        "hand reaches toward the mug; by 1.0 second her fingers close around the curved handle with "
        "her thumb bracing the near wall. At 1.4 seconds she lifts the mug straight off the desk and "
        "draws it inward, bringing it upright to chest height by 2.2 seconds. Her lips pause closed "
        "at 2.5 seconds, then resume at 3.4 seconds.",
        E_OVERLAY,
    ),
    prompt(
        E_MM, E_STYLE, E_STATIC_MUG_HELD, E_RET,
        "In <Scene1>, <Subject1> holds <Subject2> at chest height, turns its handle and speaks.",
        "At 0.0-4.0 seconds, the fixed eye-level medium shot holds <Subject1> in <Scene1> with "
        "<Subject2> upright in her left hand at chest height. Her lips close around 0.5 seconds and "
        "stay closed for about a second. At 1.2 seconds she rolls her wrist outward, turning the mug "
        "so its curved handle faces the camera, then gives it a tiny lift and settles it. At 1.7 "
        "seconds she resumes speaking while keeping the mug tilted no more than a few degrees. Her "
        "right hand makes one small open gesture below the mug. The handle stays in her grip and "
        "the mug remains a single object.",
        E_OVERLAY,
    ),
    prompt(
        E_MM, E_STYLE, E_STATIC_MUG_HELD, E_RET,
        "In <Scene1>, <Subject1> sets <Subject2> back on the desk, releases it and keeps speaking.",
        "At 0.0-4.0 seconds, the fixed eye-level medium shot continues in <Scene1>. <Subject1>'s lips "
        "close through the first second. At 0.3 seconds her left arm begins lowering the mug; at 1.0 "
        "second its base meets the white laminate near where it first stood. Her fingers remain on "
        "the handle briefly, then release and withdraw while <Subject2> stays upright on the desk. "
        "She speaks from about 1.0 second, gives a small nod at 2.4 seconds and pauses briefly at "
        "2.9 seconds. The mug does not shift, duplicate or vanish.",
        E_OVERLAY,
    ),
    prompt(
        "None", E_STYLE, E_STATIC_MUG_DESK, "None",
        "In <Scene1>, <Subject1> speaks with both hands free, then gives a small farewell wave.",
        "At 0.0-5.0 seconds, the fixed eye-level medium shot holds <Subject1> in <Scene1> with "
        "<Subject2> standing untouched at her left. Her mouth moves at the opening, then her lips "
        "close around 1.1 seconds. At 1.9 seconds she resumes speaking. Around 2.8 seconds she "
        "raises her right hand to shoulder height beside her face, palm toward the lens, and gives "
        "a small warm wave from the wrist. The hand settles beside her cheek clear of her mouth as "
        "she smiles. Her left hand remains on the desk; the closing beat holds with a relaxed smile.",
        E_OVERLAY,
    ),
]


CASES = {"A": A, "B": B, "C": C, "D": D, "E": E}


def validate(text: str, case: str, index: int, duration: float) -> None:
    headings = [
        "# Multimodal Input Description",
        "# Visual Style",
        "# Static Description",
        "# Retention Analysis",
        "# Shot Overview",
        "# Dynamic Description",
        "# Frame Overlays",
    ]
    positions = [text.find(h) for h in headings]
    if any(pos < 0 for pos in positions) or positions != sorted(positions):
        raise ValueError(f"{case} S{index}: missing or out-of-order headings")
    expected = f"At 0.0-{duration:.1f} seconds,"
    if expected not in text:
        raise ValueError(f"{case} S{index}: dynamic must open with {expected!r}")
    if "None" in text.split("# Multimodal Input Description", 1)[1].split(
            "# Visual Style", 1)[0] == False:  # pragma: no cover
        pass


def main() -> int:
    original_dir = BASE / "prompts"
    compact_dir = BASE / "prompts_compact"
    compact_dir.mkdir(exist_ok=True)
    manifest = []
    for case, segments in CASES.items():
        original = json.loads((original_dir / f"case{case}.json").read_text(encoding="utf-8"))
        if len(original) != len(segments):
            raise ValueError(f"{case}: expected {len(original)} segments, got {len(segments)}")
        out = []
        for index, (src, text) in enumerate(zip(original, segments)):
            time_range = src["time_range"]
            duration = time_range[1] - time_range[0]
            validate(text, case, index, duration)
            out.append({"time_range": list(time_range), "prompt": text})
            manifest.append({
                "case": case,
                "segment": index,
                "time_range": time_range,
                "original_chars": len(src["prompt"]),
                "compact_chars": len(text),
                "ratio": round(len(text) / len(src["prompt"]), 3),
            })
        (compact_dir / f"case{case}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    (compact_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total_orig = sum(x["original_chars"] for x in manifest)
    total_new = sum(x["compact_chars"] for x in manifest)
    print(f"built {len(manifest)} segments: {total_orig} -> {total_new} chars "
          f"({total_new / total_orig:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
