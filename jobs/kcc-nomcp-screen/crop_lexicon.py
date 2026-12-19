"""Crop lexicon for KCC (copied verbatim from overnight w12 scripts/crop_lexicon.py).

Vegetable definitions (source: Horticultural Statistics at a Glance 2023, MoA&FW, Table 1.2 Vegetables block and the
Input Survey 2016-17 vegetable list in the same book):
  VEG_STRICT = HSaG vegetables minus items that are also staple, spice or field crops
  VEG_BROAD  = VEG_STRICT + potato, onion, sweet potato, tapioca, yam, chilli, guar, mushroom, watermelon, muskmelon, garlic
"""
import re

CROP_RX = {
    # ---- strict vegetables
    "brinjal": r"brinjal|egg\s*plant|baing[ae]n|baigan|bengan|baingun|\bbegun\b|\bvangi\b|vangan|ringan|ringna|kath?(th)?ir[iy]kk?ai|kathari\s*kai|vankaya|बैंगन|बैगन|भंटा|रिंगण|વંગ|રીંગણ|கத்தரி|వంకాయ",
    "tomato": r"tomato|tamatar|tamater|tameta|thakkali|टमाटर|टमाटा|ટામેટ|தக்காளி|టమాట",
    "okra": r"\bokra\b|bhindi|bhendi|bhendee|\bbendi\b|lady'?s?\s*finger|vendakkai|bendakaya|भिंडी|भिन्डी|भेंडी|ભીંડ|வெண்டை|బెండ",
    "cauliflower": r"cauliflower|cauli\s*flower|ph?ool\s*-?\s*gob?hi|फूलगोभी|फूल\s*गोभी|ફ્લાવર",
    "cabbage": r"cabbage|patta\s*gob?hi|bandh?\s*gob?hi|पत्तागोभी|पत्ता\s*गोभी|बंदगोभी|बंद\s*गोभी|કોબી|முட்டைகோஸ்|క్యాబేజీ",
    "cole": r"(?<!sarson )(?<!sarso )\bgob?hi\b(?!\s*sars)|\bgobi\b|knol[\s\-]*khol|kohl\s*rabi|ganth\s*gobhi|broccoli|brussels?|chinese\s*cabbage|गोभी(?!\s*सरसों)|गांठगोभी",
    "capsicum": r"capsicum|bell\s*pepper|shimla\s*mirch|simla\s*mirch|शिमला\s*मिर्च",
    "gourd": r"gourd|\b(smooth|ridge|sponge|bottle|bitter|snake|ash|pointed)\s*guard|\blauki\b|\bloki\b|\bghiya\b|dudhi|karela|karel[ae]|\btori\b|torai|turai|tinda|kundru|kunduru|parwal|parval|\bkoval\b|\bpetha\b|chapp?an\s*kaddu|squash|long\s*melon|kakri|sorakaya|pavakk?ai|kakara|लौकी|घीया|करेला|तोरई|तोरी|टिंडा|परवल|कुंदरू|દૂધી|કારેલા|சுரை|பாகற்|పొట్ల|కాకర",
    "cucumber": r"cucumber|kheera|\bkhira\b|kakdi|ककड़ी|ककडी|खीरा|કાકડી|வெள்ளரி|దోస",
    "pumpkin": r"pumpkin|\bkaddu\b|sitaphal\s*\(|kashiphal|कद्दू|काशीफल|કોળ",
    "radish": r"radish|\bmooli\b|\bmuli\b|मूली|મૂળા|முள்ளங்கி",
    "carrot": r"carrot|\bgajar\b|गाजर|ગાજર",
    "turnip": r"turnip|shalgam|saljam|शलजम",
    "beetroot": r"beet\s*root|garden\s*beet|चुकंदर",
    "peaveg": r"pea\s*\(vegetable\)|garden\s*peas?|green\s*peas?|vegetable\s*peas?|butter\s*peas?|\bmatar\b|\bmattar\b|मटर",
    "beans": r"french\s*beans?|^beans?$|green\s*beans?|cowpea\s*\(veg|dolichos|lab\s*lab|cluster\s*beans?|broad\s*beans?|yard\s*long|indian\s*beans?|winged\s*beans?|runner\s*beans?|\bsem\b|\bbeans\b|फ्रासबीन|फ्रेंचबीन|सेम\b|બીન્સ|பீன்ஸ்",
    "leafy": r"spinach|palak|leafy\s*veg|chaulai|lettuce|\bsaag\b|पालक|चौलाई|પાલક",
    "drumstick": r"drum\s*stick|moringa|sahjan|sehjan|sahijan|munga\b|सहजन|મરઘી|முருங்கை|మునగ",
    "tuberveg": r"colocasia|\barbi\b|\barvi\b|\barum\b|elephant\s*foot|surankand|\bsuran\b|jimikand|jimikand|amorphophallus|amarphophallus|अरबी|घुइयां|सूरन|जिमीकंद",
    # ---- broad-only vegetables
    "chilli": r"(?<!shimla )(?<!simla )chill?i|chilly|chilies|\bmirchi?\b|milagai|mirapa|\bmarcha\b|(?<!शिमला )मिर्च|મરચ|மிளகாய்|మిర్చి|మిరప",
    "onion": r"onion|\bpya[jz]\b|\bkanda\b|प्याज|ડુંગળી|வெங்காய|ఉల్లి",
    "garlic": r"garlic|lahsun|lehsun|lasun|लहसुन|લસણ|பூண்டு|వెల్లుల్లి",
    "potato": r"(?<!sweet )potato|\baa?lu\b|\baloo\b|batata|आलू|બટાક|உருளை|బంగాళ",
    "sweetpotato": r"sweet\s*potato|shakarkand|शकरकंद",
    "tapioca": r"tapioca|cassava|maravalli|kappa\b",
    "yam": r"greater\s*yam|\byam\b",
    "guar": r"\bguar\b|ग्वार",
    "mushroom": r"mushroom|मशरूम",
    "watermelon": r"water\s*melon|tarbuj|tarbooj|तरबूज",
    "muskmelon": r"musk\s*melon|kharbuj|kharbooj|^melon$|खरबूज",
    # ---- crops named in other rules (not vegetables)
    "paddy": r"paddy|\brice\b|\bdhan\b|धान|ડાંગર|நெல்|వరి", "basmati": r"basmati|बासमती",
    "wheat": r"(?<!buck )wheat|gehu|gehun|गेहूं|गेहूँ|ઘઉં", "sorghum": r"sorghum|jowar|ज्वार",
    "soybean": r"soya?\s*bean|सोयाबीन", "castor": r"castor|arandi|अरंडी", "sunflower": r"sunflower|सूरजमुखी",
    "mango": r"mango|\baam\b|आम\b", "grape": r"grape|angoor|अंगूर", "jute": r"\bjute\b", "cardamom": r"cardamom|elaichi",
    "guava": r"guava|amrood|amrud|अमरूद", "groundnut": r"groundnut|peanut|mung\s*phalli|मूंगफली|મગફળી",
    "ber": r"^ber$|\bber\b|बेर", "citrus": r"citrus|orange|lemon|acid\s*lime|mosambi|kinnow|santra|संतरा|नींबू|मौसमी",
    "tobacco": r"tobacco|तम्बाकू|તમાકુ", "tea": r"^tea$|\btea\s*(garden|bush|plant)", "sugarcane": r"sugarcane|\bganna\b|गन्ना|શેરડી",
    "apple": r"(?<!custard )(?<!wood )\bapple\b|सेब", "banana": r"banana|केला", "papaya": r"papaya|पपीता",
    "pomegranate": r"pomegranate|anar\b|अनार", "sapota": r"sapota|chiku", "litchi": r"litchi", "strawberry": r"strawberry",
    "cotton": r"cotton|kapas|कपास", "cumin": r"cumin|jeera|जीरा", "pea": r"field\s*peas?|(?<!chick )(?<!pigeon )\bpeas?\b(?!\s*nut)",
    "maize": r"maize|makka|मक्का", "mustard": r"mustard|sarson|सरसों", "chickpea": r"bengal\s*gram|chick\s*pea|\bchana\b|चना",
}
CROP_RE = {k: re.compile(v) for k, v in CROP_RX.items()}

VEG_STRICT = {"brinjal", "tomato", "okra", "cauliflower", "cabbage", "cole", "capsicum", "gourd", "cucumber", "pumpkin",
              "radish", "carrot", "turnip", "beetroot", "peaveg", "beans", "leafy", "drumstick", "tuberveg"}
VEG_BROAD = VEG_STRICT | {"chilli", "onion", "garlic", "potato", "sweetpotato", "tapioca", "yam", "guar", "mushroom",
                          "watermelon", "muskmelon"}
FRUIT = {"apple", "mango", "grape", "guava", "citrus", "ber", "banana", "papaya", "pomegranate", "sapota", "litchi",
         "watermelon", "muskmelon", "strawberry"}
RAWFV = {"tomato", "cucumber", "radish", "carrot", "leafy", "apple", "mango", "grape", "guava", "citrus", "ber", "banana",
         "papaya", "pomegranate", "sapota", "litchi", "watermelon", "muskmelon", "strawberry"}


def crops_in(text):
    """Set of crop keys mentioned in text (lower-cased inside)."""
    t = text.lower()
    ks = {k for k, rx in CROP_RE.items() if rx.search(t)}
    if "sweetpotato" in ks: ks.discard("potato")
    if "capsicum" in ks and not re.search(r"(?<!shimla )(?<!simla )chill?i|mirchi\b", t): ks.discard("chilli")
    if ks & {"cauliflower", "cabbage"}: ks.discard("cole")
    if "peaveg" in ks: ks.discard("pea")
    if "tuberveg" in ks: ks.discard("yam")
    if "basmati" in ks: ks.add("paddy")
    if "rajma" in t: ks.discard("beans")
    if re.search(r"gob?hi\s*sars|गोभी\s*सरसों", t): ks.discard("cole"); ks.add("mustard")
    return ks
