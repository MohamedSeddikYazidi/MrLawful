"""Arabizi (Tunisian Derja in Latin script) -> Arabic script, applied to queries before retrieval.

Why: the law is written in Arabic and French, and multilingual-e5 has seen almost no Arabizi.
"9adech men nhar 3otla 3andi fel 3am?" is noise to the embedder (dev MRR@10 = 0.00 for the base
model, 0.04 after fine-tuning), while the same question in Arabic script ("قداش من نهار عطلة
عندي في العام؟") is understood. Transliterating first turns an unsolved problem into the
Derja-in-Arabic-script case, which retrieval already handles.

Two layers, both best-effort:
1. WORDS: frequent Derja words and legal/everyday vocabulary with their usual Arabic spelling
   (several Latin spellings per word, since Arabizi has no standard orthography).
2. Character rules for any other word: Arabizi digits (3=ع 7=ح 9=ق 5=خ 2=ء 8=غ), digraphs
   (ch/sh=ش kh=خ gh=غ th=ث dh=ذ ou=و), short vowels dropped, word-final -a -> ة, and the
   article / prepositions glued to nouns (el-, fel, lel, mel, bel, w-).
French loanwords common in Derja (patron, congé, contrat...) are mapped to their Derja/legal
Arabic equivalents in WORDS. Tokens that are not Latin words (numbers, Arabic) are kept as is.
"""
from __future__ import annotations

import re
import unicodedata

WORDS: dict[str, str] = {}


def _add(arabic: str, *spellings: str) -> None:
    for s in spellings:
        WORDS[s] = arabic


# --- question words, pronouns, particles ---------------------------------------------------
_add("شنوة", "chnowa", "chnoua", "chnouwa", "chnouwa", "chnwa", "chnoa", "chnou", "chno")
_add("شنية", "chniya", "chnia", "chneya", "chnya", "chniye")
_add("شكون", "chkoun", "chkon", "chkun", "shkoun", "chkoon")
_add("كيفاش", "kifech", "kifach", "kifeh", "kifesh", "kifash", "kifechi")
_add("علاش", "3lech", "alech", "3lach", "3lash", "3leh", "3lesh")
_add("وقتاش", "wa9tech", "we9tech", "wakteh", "waqtech", "wa9tach", "wa9tesh", "wakteh")
_add("قداش", "9adech", "qadech", "kadech", "9adeh", "qadesh", "9addech", "9adesh", "qaddech", "9ades")
_add("وين", "win", "wein", "wen", "winou", "wina")
_add("فما", "famma", "fama", "fame", "femma", "fema")
_add("فماش", "famech", "famach", "famesh", "fammech")
_add("نجم", "nejem", "najem", "nejjem", "najjem", "njem", "nejm", "nnajem", "nnejem")
_add("تنجم", "tnajem", "tnejem", "tnajjem", "tnejjem", "tnajam")
_add("ينجم", "ynajem", "ynejem", "ynajjem", "ynejjem", "ynajam", "ynejm")
_add("ينجمو", "ynajmou", "ynejmou", "ynajjmou", "ynajmo")
_add("ما نجمش", "manajemch", "manejemch", "manajmch", "ma njemch")
_add("لازم", "lazem", "lezem", "lazim", "lezim", "lazm")
_add("لازمني", "lezemni", "lazemni", "lazmni")
_add("لازمها", "lazemha", "lezemha")
_add("يلزم", "yelzem", "yelzim")
_add("باش", "bech", "bach", "besh", "bash", "bich")
_add("موش", "mouch", "moch", "mech", "mush", "mich", "mosh")
_add("برشا", "barcha", "barsha", "barcha", "berchа")
_add("توا", "tawa", "taw", "twa", "tawwa")
_add("كان", "ken", "kan", "kenn", "kane")
_add("إذا", "itha", "idha", "iza", "ida", "ithe", "idhe", "5itha")
_add("كي", "ki", "kif")
_add("اما", "ama", "amma")
_add("ولا", "wala", "walla", "willa", "wille")
_add("زادة", "zeda", "zada", "zeda", "zadeh")
_add("يعني", "ya3ni", "ye3ni", "yaani")
_add("عندي", "3andi", "andi", "3ndi", "3endi")
_add("عندك", "3andek", "3andik", "3ndek")
_add("عندو", "3andou", "3andu", "3ando", "3ndou")
_add("عندها", "3andha", "3ndha", "3endha")
_add("عندهم", "3andhom", "3andhum", "3ndhom")
_add("عندنا", "3anna", "3andna")
_add("ما عنديش", "ma3andich", "ma3ndich", "ma3andech", "ma3andi")
_add("متاع", "mte3", "mta3", "mt3", "mtaa", "mte")
_add("متاعي", "mte3i", "mta3i", "mt3i")
_add("متاعك", "mte3ek", "mta3ek", "mte3k")
_add("متاعو", "mte3ou", "mta3ou", "mta3o", "mte3o", "mta3u")
_add("متاعها", "mte3ha", "mta3ha")
_add("متاعنا", "mte3na", "mta3na")
_add("متاعهم", "mte3hom", "mta3hom")
_add("أنا", "ena", "ana", "eni", "aana")
_add("انت", "enti", "inti", "inta", "enta", "inty")
_add("هو", "howa", "houwa", "huwa", "houa")
_add("هي", "hiya", "heya", "hya")
_add("هوما", "houma", "huma", "homa")
_add("احنا", "a7na", "e7na", "ahna")
_add("في", "fi", "f", "fil")
_add("من", "men", "min", "mn")
_add("على", "3al", "3la", "3ala", "3lih", "ala")
_add("مع", "m3a", "ma3", "m3")
_add("بلا", "bla", "blech", "bilech", "blesh", "bilesh")
_add("ما", "ma")
SKIP = {"les", "de", "des", "du", "et", "en", "un", "une", "d", "l'", "au", "aux"}  # French articles in mixed Derja
_add("لا", "la", "le")
_add("و", "w", "we", "wa")
_add("ب", "b", "bi")
_add("ل", "l", "li")
_add("بعد", "ba3d", "ba3ed", "ba3", "baad")
_add("قبل", "9bal", "qabl", "9bel", "qbal", "kbal", "9abl")
_add("كل", "kol", "koll", "kull", "kul")
_add("حتى", "7atta", "7ata", "hatta")
_add("هذا", "hedha", "hetha", "hadha", "hatha", "hedhe", "hada")
_add("هذي", "hedhi", "hethi", "hadhi")
_add("اللي", "eli", "elli", "illi", "lli", "li")
_add("نهار", "nhar", "nhaar", "nar")
_add("نهارات", "nharat", "nharet")
_add("عام", "3am", "3em", "aam")
_add("شهر", "chhar", "chahr", "shahr", "chhr", "chaher")
_add("شهور", "chhour", "shhor", "chhor", "chhur", "shhour")
_add("جمعة", "jem3a", "jom3a", "jim3a")
_add("وقت", "wa9t", "we9t", "waqt", "wakt")
_add("ساعة", "se3a", "sa3a", "s3a")
_add("ساعات", "swaye3", "sa3at", "se3at")
_add("سنة", "sna", "sana", "snin")
_add("عمر", "3omr", "3mor", "omr", "3omor")
_add("الناس", "ennes", "enes", "nes", "ennas")
_add("حد", "7ad", "had", "7add")
_add("حاجة", "7aja", "haja")
_add("حوايج", "7wayej", "hwayej")
_add("شيء", "chay", "chi")
# --- work ----------------------------------------------------------------------------------
_add("خدمة", "5edma", "khedma", "5adma", "khidma", "5idma", "5dma")
_add("نخدم", "nekhdem", "n5dem", "n5adem", "nekhdim", "n5edem", "n5addem", "nekhdem", "nkhdem")
_add("يخدم", "ya5dem", "yekhdem", "y5dem", "yakhdem")
_add("خدمت", "khdimt", "5dimt", "khdemt", "5demt")
_add("خدام", "5addem", "khaddem", "5edem", "5adem")
_add("خدامة", "5addema", "khaddema")
_add("باترون", "patron", "batron", "baatron", "batroun", "el-batron", "elbatron")
_add("شهرية", "chehriya", "chahriya", "chhariya", "chehrya", "chahriyya", "chehria", "chahria", "chahrya")
_add("أجر", "ajr", "ajer", "ojra", "2ajr")
_add("عطلة", "3otla", "3tla", "otla", "3otlat", "3otlet", "conge", "congé", "konje", "konji", "congés")
_add("راحة", "ra7a", "raha", "r7a", "ra7et")
_add("عقد", "contrat", "kontra", "kontrat", "3a9d", "3akd", "3a9ed")
_add("طرد", "tard", "trad", "tardouni", "tarduni", "yatrodni", "yetrodni", "yatrdni", "trdouni", "yatrod", "tradouni")
_add("شغل", "chogl", "chghol", "choghl", "shoghl", "chghel", "chegl", "choghol")
_add("عامل", "3amel", "amel", "3amil")
_add("العمال", "el3oumel", "3oumel", "3ommal", "3omal")
_add("الضمان الاجتماعي", "cnss", "sécurité", "securite")
_add("تأمين", "ta2min", "ta2meen", "assurance", "tamin")
_add("تقاعد", "retraite", "ta9a3od", "t9a3od", "ta9a3d")
_add("نقابة", "syndicat", "ni9aba", "n9aba", "nekaba")
_add("إضراب", "greve", "grève", "idhrab", "edhrab", "2idhrab")
_add("تجربة", "essai", "tajriba", "tajrba", "t9a3od")
_add("ترسيم", "titularisation", "tarsim", "tersim")
_add("خلاص", "5las", "khlas", "5alas")
_add("يخلصني", "y5allasni", "ykhallasni", "y5alesni", "y5alasni", "ykhalasni", "y5allesni", "y5alles")
_add("يعطيني", "ya3tini", "ya3teni", "a3tini", "y3tini", "ya3tinich")
_add("شهادة", "chahada", "chahadet", "chhada", "shahada")
_add("حادث", "accident", "7adeth", "7adith")
_add("مرض", "maladie", "mardh", "mardha", "mridh")
_add("ولادة", "wleda", "wilada", "welada", "maternité", "maternite")
_add("اتفاقية", "convention", "itifa9iya", "ittifa9iya")
_add("شركة", "chrika", "charika", "chirka", "société", "societe")
# --- family ----------------------------------------------------------------------------------
_add("مرا", "mra", "mara", "mraa")
_add("مرتي", "mrati", "mertì", "mreti", "mrti")
_add("راجل", "rajel", "rajl", "rajil", "raajel")
_add("راجلي", "rajli", "rajeli", "rajlii", "rajlek")
_add("زواج", "zawej", "zawaj", "zwej", "zweej", "mariage", "zawaj")
_add("يعرس", "ya3res", "yi3res", "y3ares", "ytzawwej", "yetzawej")
_add("نعرس", "ne3res", "n3arres", "n3ares", "netzawej", "netzawwej")
_add("عرس", "3ers", "3res", "3ors", "3ras")
_add("طلاق", "tla9", "tala9", "tlaq", "tle9", "divorce", "tla2")
_add("صغار", "sghar", "sgher", "sghor", "sghir", "s8ar", "s8ir", "enfants")
_add("ولد", "weld", "wild", "ould")
_add("أولاد", "wled", "wlad", "awled", "wledi", "awlad")
_add("ولدي", "weldi", "wildi", "ouldi")
_add("بنت", "bent", "bint", "binti", "benti")
_add("بنات", "bnet", "bnat", "bnèt")
_add("حضانة", "7adhana", "7adana", "hadhana", "7dhana", "garde")
_add("نفقة", "nafa9a", "nfa9a", "nafaqa", "nafa9et", "pension")
_add("ميراث", "wirth", "werth", "wireth", "mirath", "mirath", "wrath", "héritage", "heritage")
_add("يورث", "yorth", "yewreth", "yourth", "yewrith", "torath", "tourth", "worrethni", "wrathni")
_add("بابا", "baba", "bouya", "papa")
_add("أمي", "omi", "ommi", "oummi", "mama", "ommek")
_add("أم", "om", "omm", "oum")
_add("أب", "ab", "abb")
_add("عائلة", "3ayla", "3a2ila", "3ayle", "famille")
_add("جدة", "jedda", "jeddti", "jadda")
_add("خت", "o5ti", "okhti", "ukhti", "o5t")
_add("خو", "5ouya", "khouya", "5ou")
_add("توفى", "towfa", "twaffa", "tewfa", "metou", "met", "mat")
_add("نسا", "nsa", "nse", "nisa")
_add("عنف", "3onf", "3unf", "violence")
_add("يضرب", "yodhrob", "yudhrob", "yedhreb", "ydhrob")
# --- state, rights, institutions ----------------------------------------------------------
_add("دولة", "dawla", "dowla", "dawlaa", "dewla", "état", "etat")
_add("دستور", "doustour", "dostour", "dostor", "dustur", "doustor", "constitution")
_add("قانون", "9anoun", "qanoun", "kanoun", "9anon", "qanun", "9anoun", "loi")
_add("قوانين", "9wanin", "qawanin", "9awanin", "lois")
_add("محكمة", "ma7kama", "m7kma", "ma7kma", "mahkama", "tribunal")
_add("قاضي", "9adhi", "9adi", "qadhi", "qadi", "juge")
_add("قضاة", "9odha", "9odhat", "qudhat", "9odhet")
_add("رئيس", "ra2is", "rayes", "rais", "raïs", "ra2iss", "président", "president", "e rayes", "erra2is")
_add("مجلس", "majles", "majlis", "mejles", "barlamen", "barlaman", "parlement", "barlamene")
_add("حكومة", "7ukuma", "7koma", "7oukouma", "hkouma", "gouvernement")
_add("وزير", "wazir", "wzir", "ministre")
_add("بلدية", "baladiya", "bladiya", "beladiya", "baladia", "municipalité")
_add("حقوق", "7ou9ou9", "7o9o9", "hokok", "7u9u9", "7qou9", "droits")
_add("حق", "7a9", "haq", "haqq", "7aq", "7ak", "droit")
_add("حقي", "7a9i", "haqi", "7aqi", "7akki")
_add("حرية", "7orriya", "7orreya", "horriya", "7oriya", "7orya", "liberté", "liberte")
_add("تعبير", "ta3bir", "t3bir", "expression")
_add("انتخابات", "ente5abat", "intikhabat", "inti5abat", "élections", "elections", "ent5abet")
_add("يصوت", "ysawet", "yessawet", "nsawet", "voter")
_add("معطيات", "donnees", "données", "ma3tayet", "m3tayet", "ma3tayat", "ma3tiyet")
_add("معلومات", "ma3loumet", "ma3loumat", "m3loumet", "information", "informations")
_add("شخصية", "chakhsiya", "chakhsia", "chakhsiyya", "personnelles", "personnel", "chakhsiyet")
_add("خاصة", "5asa", "5assa", "khassa", "privée", "privee")
_add("كاميرا", "camera", "kamera", "caméra")
_add("تسجيلات", "tasjilet", "tasjilat", "et-tasjilet", "enregistrement")
_add("هيئة", "hay2a", "hay2et", "hayaa", "instance")
_add("جيش", "jeych", "jaych", "jaich", "armée", "armee")
_add("أمن", "amn", "2amn", "police", "boulis")
_add("سجن", "sejn", "sijn", "habs", "7abs", "prison")
_add("محامي", "mo7ami", "m7ami", "avocat")
_add("دين", "din", "dine", "religion")
_add("لغة", "logha", "lougha", "lugha", "langue")
_add("ماء", "ma2", "elma")
_add("صحة", "sa77a", "sa7a", "santé", "sante")
_add("تعليم", "ta3lim", "t3lim", "9raya", "education")
_add("قراية", "9raya", "qraya", "kraya")
_add("بلاد", "blad", "bled", "bilad")
_add("تونس", "tounes", "tounis", "tunis", "tunisie")
_add("تونسي", "tounsi", "tunsi")
_add("أجنبي", "ajnabi", "2ajnabi", "étranger", "etranger")
_add("جنسية", "jinsiya", "jensiya", "nationalité", "nationalite")
_add("يطلب", "yotlob", "yetlob", "ytalab")
_add("نطلب", "notlob", "netlob", "ntaleb", "notlub", "ntlob")
_add("نشكي", "nechki", "nchaki", "nechkí", "nichki")
_add("شكاية", "chkeya", "chikaya", "chkaya", "plainte")
_add("ياخو", "ya5ou", "ya5o", "yekhou", "ye5ou", "yakhod", "yakhou", "yekhdh", "ya5edh", "ya5dh")
_add("ناخو", "na5ou", "nekhou", "n5odh", "na5odh", "nekhdh", "n5ou", "nekhou")
_add("يحب", "y7eb", "yheb", "y7ib")
_add("نحب", "n7eb", "nheb", "n7ib")
_add("تحب", "t7eb", "theb", "t7ib")
_add("يقرا", "ye9ra", "yaqra", "y9ra")
_add("يدخل", "yodkhol", "yod5ol", "yedkhel", "yed5el")
_add("داري", "dari", "dar", "darna")
_add("فلوس", "flous", "flus", "argent")
_add("خطية", "5tiya", "khtiya", "khatiya", "amende")

# --- frequent words found in the citizen arabizi questions -----------------------------------
_add("غير", "ghir", "gheir", "ghayr")
_add("فيها", "fiha", "fih_a")
_add("فيه", "fih", "fiih")
_add("بيه", "bih", "bihom")
_add("واحد", "wa7ed", "wahed", "we7ed")
_add("واحدة", "wa7da", "wahda")
_add("أخرى", "o5ra", "okhra", "ukhra")
_add("آخر", "e5er", "akher", "a5ir", "e5or")
_add("يكون", "ykoun", "ykon", "yekoun")
_add("تكون", "tkoun", "tkon")
_add("يعمل", "ya3mel", "ya3mil", "y3mel")
_add("تعمل", "ta3mel", "t3mel")
_add("نعمل", "na3mel", "n3mel", "na3mlou", "n3amlou")
_add("عقوبة", "3o9ouba", "3o9oba", "3ou9ouba", "sanction")
_add("خويا", "khoya", "5ouya", "khouya", "5oya", "5owya")
_add("خوت", "khout", "5out", "khoutou", "5outi")
_add("عليا", "3liya", "3laya", "aliya")
_add("عليه", "3lih", "3leh", "3lih")
_add("علينا", "3lina", "3lena")
_add("وسام", "wisam", "wsam", "wissam")
_add("إدارة", "idara", "edara", "administration")
_add("ولا", "wla", "wela", "wella")
_add("لازمو", "lazmou", "lezmou", "lazemhom")
_add("رخصة", "rokhsa", "ro5sa", "rokhsa", "permis", "licence")
_add("ترخيص", "tarkhis", "tar5is", "autorisation")
_add("نائب", "nayeb", "na2ib", "naib", "député", "depute")
_add("نواب", "nouweb", "nouwab", "nwab")
_add("هل", "hal")
_add("ينجمو", "najmou", "nnajmou", "ynajmou", "ynejmou")
_add("عند", "3and", "3end")
_add("حومة", "7ouma", "7oumetna", "7oma", "houma")
_add("تعويض", "ta3wid", "t3wid", "ta3widh", "indemnité", "indemnite")
_add("نفس", "nafs", "nefs")
_add("مشتركة", "collective", "mochtaraka", "mouchtaraka")
_add("خلا", "khalla", "5alla", "5alla")
_add("عمي", "3mi", "3ammi", "3mmi")
_add("رئيس", "rayis", "ra2iss")
_add("قضية", "9adhiya", "9athiya", "qadhiya", "9adhia", "9adiya", "affaire")
_add("نمشي", "nemchi", "nimchi")
_add("جهة", "jihet", "jiha", "jeha", "région", "region")
_add("ناخذ", "nakhdh", "na5dh", "nekhdh")
_add("تكوين", "takwin", "tekwin", "formation")
_add("معلم", "m3allem", "m3alem", "mou3allim")
_add("بطاقة", "carte", "beta9a", "bita9a")
_add("يصير", "ysir", "yesir", "ysirr")
_add("صار", "sar", "sarit", "sarou")
_add("يموت", "ymout", "ymot", "yemout")
_add("يرث", "yerth", "yarith", "yewreth")
_add("تدريب", "tadrib", "tedrib", "stage")
_add("نصف", "nos", "nouss", "nousf", "nesf", "moitié", "moitie")
_add("ثلث", "ethlesh", "thoulth", "tholth", "tholoth", "elthlesh")
_add("عملة", "3amla", "3omla", "3oumel")
_add("أكثر", "akther", "aktar", "aktheur", "akter")
_add("أقل", "a9al", "a9all", "a9el", "aqal")
_add("يحدد", "y7added", "y7aded", "y7adid")
_add("عضو", "3odhw", "3odhou", "3odw", "membre")
_add("ممثل", "représentant", "representant", "momathel", "momathil")
_add("معطيات", "mo3tayet", "mo3tayat", "mou3tayet")
_add("دستورية", "dostouriya", "destouriya", "doustouriya", "dostouria", "constitutionnelle")
_add("مشروع", "machrou3", "mashrou3", "projet")
_add("متدرب", "motadarreb", "motadareb", "stagiaire")
_add("بين", "bin", "bine", "bein")
_add("غلطة", "ghalta", "ghalte", "erreur", "faute")
_add("غلط", "ghalet", "ghlet", "ghalt")
_add("يخدمو", "yekhdmou", "ye5dmou", "yikhdmou")
_add("تخدم", "tekhdem", "te5dem", "t5dem")
_add("مرة", "marra", "mara2", "merra")
_add("لجنة", "lajna", "lejna", "commission")
_add("سوايع", "sway3", "swaye3")
_add("مسؤول", "mas2oul", "mas2ol", "mes2oul", "responsable")
_add("توفات", "towfet", "twaffet", "tewfet")
_add("يتوفى", "youfa", "yetwaffa", "yetwefa")
_add("يعطي", "ya3ti", "ya3tih", "y3ti")
_add("يخلص", "ykhalles", "y5alles", "ykhales")
_add("نخلص", "n5alles", "nkhalles", "n5ales")
_add("صحفي", "journaliste", "sa7afi", "s7afi")
_add("متفقد", "mtafa99ed", "motafa99ed", "inspecteur")
_add("كبير", "kbir", "kebir", "kbira")
_add("صغير", "sghir", "esghir", "s8ir", "sghira")
_add("حاجات", "7ajet", "7ajat")
_add("تحكيم", "ta7kim", "tahkim", "arbitrage")
_add("يشوف", "ychouf", "yechouf", "ychof")
_add("موافقتي", "mouwef9ti", "mouwaf9ti", "mwaf9ti")
_add("موافقة", "mouwef9a", "mouwafa9a", "accord", "consentement")
_add("استئناف", "isti2naf", "esti2naf", "appel")
_add("مهني", "mihani", "mihaniya", "professionnelle", "professionnel")
_add("مدة", "modda", "moudda", "mada", "durée", "duree")
_add("حكم", "7okm", "7oukm", "jugement")
_add("جلسة", "jalsa", "jalsat", "jelsa", "audience")
_add("يكمل", "ykammel", "ykamel", "ykemmel")
_add("طلب", "talab", "tleb", "demande")
_add("زوز", "zouz", "zoz", "jouj")
_add("إجازة", "ijaza", "ejaza")
_add("حملة", "7amla", "7amlet", "campagne")
_add("أداء", "taxe", "impôt", "impot", "2ada2")
_add("يتعاقب", "yet3a9eb", "yit3a9eb", "yet3a9bou", "yet3a9bo")
_add("حانوت", "7anout", "7anut", "boutique")
_add("بحث", "ba7th", "ba7ath", "enquête", "enquete")
_add("قديمة", "9dima", "qdima", "9dim")
_add("برك", "bark", "berk", "kahaw")
_add("جريدة", "jarida", "jorida", "journal")
_add("مني", "minni", "menni", "mini")
_add("خاطر", "khater", "5ater", "5atr", "khatr")
_add("مشكل", "mochkel", "mouchkel", "mochkla", "problème", "probleme")
_add("خطر", "5atar", "khatar", "5tar", "danger")
_add("مستشارين", "mostacharin", "mostacharine", "mostachar", "conseillers")
_add("جديدة", "jdida", "jdid", "jdide")
_add("برا", "barra", "bara")
_add("نوافق", "nwafe9", "nwaf9", "nwafeq")
_add("انتخابات", "intikhabet", "ente5abet", "ent5abet")
_add("إجراءات", "ijra2at", "ejra2at", "procédure", "procedure")
_add("بلاصتو", "blastou", "blasstou", "blasso")
_add("أيام", "ayyam", "ayam", "iyem", "jours")
_add("أوراق", "awra9", "awraq", "wra9", "papiers", "documents")
_add("يخدم", "ykhaddem", "y5addem", "ye5dem")
_add("شركة", "char9a", "charika", "chariket", "ech-charika", "echarika", "chirket", "charikat")
_add("معمل", "ma3mel", "m3mel", "usine")
_add("دائرة", "dayret", "dayra", "da2ira", "dayrat")
_add("حاكم", "7akem", "7akim", "hakem")
_add("ورث", "warth", "werth", "wirth")
_add("وارث", "warith", "el-warith", "wareth", "héritier", "heritier")
_add("إذن", "idhn", "idhen", "2idhn", "2idni", "permission")
_add("أسرة", "ousra", "osra", "usra")
_add("حقوقي", "7o9ou9i", "7ou9ou9i")
_add("حقوقها", "7o9ou9ha", "7ou9ou9ha")
_add("حريتنا", "7orriyetna", "7orriyitna")
_add("مفقود", "mf9oud", "mafqoud", "maf9oud", "disparu")
_add("محجوزة", "ma7jooza", "ma7jouza", "m7jouza")
_add("يلقاوه", "yel9awuh", "yel9awh", "yal9awh")
_add("الكورونا", "corona", "covid")
_add("داخلي", "eddakhli", "dakhli", "da5li", "intérieur", "interieur")
_add("معارضة", "mo3aradha", "mou3aradha", "opposition")
_add("أطباء", "et-tobba", "tobba", "atibba", "médecins", "medecins")
_add("فلاحية", "fle7iya", "fla7iya", "agricole")
_add("رسمية", "rasmia", "rasmiya", "officielle")
_add("كتابة", "ktaba", "bktaba", "kteba", "écrit", "ecrit")
_add("نهائي", "nihe2i", "niha2i", "nihe2iyan", "définitif", "definitif")
_add("يسكروه", "ysakrouh", "ysakkrouh")
_add("صحة", "essa77a", "sa77a")
_add("مصاريف", "masarif", "mesarif", "frais")
_add("خسرت", "5sert", "khsert", "5sart")
_add("نرجع", "nraja3", "nrajja3", "nerja3")
_add("يستعمل", "yesta3mel", "yista3mel", "yesta3mlou")
_add("خدمتي", "5edmti", "khedmti", "5idmti")
_add("ينظم", "ynadhem", "ynadhdhem", "ynadhm", "ynaddhem")
_add("يستشيرني", "yestachirni", "yistachirni")
_add("يضغط", "yodhghot", "yedhghot")
_add("ننتخب", "nentakhbouch", "nentakhbou", "nent5ab")
_add("يتصرف", "yetsarref", "yetsarraf")
_add("وحدو", "wa7dou", "wahdou", "wa7do")
_add("فلوسو", "flousou", "flouso")
_add("يقيد", "t9ayyed", "y9ayyed", "t9ayed")
_add("يحل", "y7el", "y7ell", "dissoudre")
_add("يشدني", "ychedni", "ychednni")
_add("قرار", "9rar", "qrar", "9arar", "décision", "decision")
_add("الشغل", "ech-chghol", "echoghl", "ech-choghl", "echchoghl")
_add("المرض", "mridh")
_add("معاه", "m3ah", "m3eh", "ma3ah")
_add("توا", "towa", "tawwa")
_add("بلاصة", "blasa", "blassa", "place")
_add("نتحول", "nethawel", "net7awel", "net7awal")
_add("بنك", "bank", "banque")
_add("تونسيين", "twensa", "tounsiyin")
_add("خمسة", "5a", "khamsa")

_DIGITS = {"3": "ع", "7": "ح", "9": "ق", "5": "خ", "2": "ء", "8": "غ", "6": "ط"}
_DIGRAPHS = [("ch", "ش"), ("sh", "ش"), ("kh", "خ"), ("gh", "غ"), ("th", "ث"), ("dh", "ذ"),
             ("ou", "و"), ("oo", "و"), ("aa", "ا"), ("ee", "ي"), ("ei", "ي"), ("iy", "ي")]
_CONS = {"b": "ب", "t": "ت", "j": "ج", "d": "د", "r": "ر", "z": "ز", "s": "س", "f": "ف",
         "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه", "w": "و", "y": "ي",
         "g": "ق", "p": "ب", "v": "ف", "c": "ك", "x": "كس"}
# article/preposition glued to the next word: "fel 5edma", "lel batron", "mel dawla", "bel 9anoun"
_PREFIX_WORDS = {"el": "ال", "al": "ال", "il": "ال", "l": "ال", "e": "ال", "fel": "في ال",
                 "fil": "في ال", "lel": "لل", "lil": "لل", "mel": "من ال", "mil": "من ال",
                 "bel": "بال", "bil": "بال", "wel": "وال", "w": "و", "3al": "على ال"}
_LATIN_WORD = re.compile(r"^[a-z0-9'’-]*[a-z][a-z0-9'’-]*$")
_TOKEN = re.compile(r"[\w'’-]+|[^\w\s]", re.UNICODE)


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _chars(word: str) -> str:
    """Character-level fallback for one Latin word."""
    w = re.sub(r"(.)\1+", r"\1", word)               # doubled letters: y5allas -> y5alas
    out, i, n = [], 0, len(w)
    while i < n:
        two = w[i:i + 2]
        hit = next((ar for lat, ar in _DIGRAPHS if two == lat), None)
        if hit:
            out.append(hit); i += 2; continue
        ch = w[i]
        last = i == n - 1
        if ch in _DIGITS:
            out.append("أ" if (ch == "2" and i == 0) else _DIGITS[ch])
        elif ch in _CONS:
            out.append(_CONS[ch])
        elif ch == "a":
            if i == 0:
                out.append("ا")
            elif last:
                out.append("ة" if n >= 4 and w[i - 1] not in "hny" else "ا")
        elif ch in "ie":
            if i == 0:
                out.append("ا")
            elif ch == "i":
                out.append("ي")
        elif ch in "ou":
            if i == 0 or last:
                out.append("و")                       # "omm", "malo": long/edge vowel
            # medial single o/u is a short vowel: 7okm -> حكم
        i += 1
    return "".join(out)


_FRENCH_ACCENTS = re.compile(r"[éèêëàâçîïôûùœ]", re.I)


def _word(token: str) -> str:
    t = _strip_accents(token.lower()).replace("’", "'")
    if t in WORDS:
        return WORDS[t]
    if _FRENCH_ACCENTS.search(token):        # "préavis", "sécurité": a French word inside Derja, keep it
        return token
    # "el-batron", "ech-chghol", "et-tasjilet", "l-om": assimilated article + word
    m = re.fullmatch(r"(?:e[lstdnrzc]h?|a[l]|l)-(.+)", t)
    if m:
        rest = m.group(1)
        return "ال" + (WORDS.get(rest) or _chars(rest)).removeprefix("ال")
    t = t.replace("'", "").replace("-", "")
    if t in WORDS:
        return WORDS[t]
    if t.startswith("e") and len(t) > 3:
        if t[1:] in WORDS:                                  # esghir -> ال + صغير
            return "ال" + WORDS[t[1:]].removeprefix("ال")
        if t[1] == t[2] and t[1] in "stdnrzlc":            # essa77a, eddakhli -> ال + ...
            rest = t[2:]
            return "ال" + (WORDS.get(rest) or _chars(rest)).removeprefix("ال")
    return _chars(t)


def is_arabizi_query(text: str) -> bool:
    """Mostly Latin letters (Arabic-script and French questions are handled elsewhere)."""
    lat = len(re.findall(r"[A-Za-z]", text))
    ar = len(re.findall(r"[؀-ۿ]", text))
    return lat > ar


def arabizi_to_arabic(text: str) -> str:
    """Transliterate an Arabizi question into Arabic script (punctuation and numbers kept)."""
    toks = _TOKEN.findall(text)
    out: list[str] = []
    glue = ""
    for tok in toks:
        low = _strip_accents(tok.lower())
        if not _LATIN_WORD.match(low):
            if glue:
                out.append(glue.strip()); glue = ""
            out.append(tok)
            continue
        if low in SKIP:
            continue
        if low in _PREFIX_WORDS and low not in WORDS:
            glue = _PREFIX_WORDS[low]
            continue
        word = _word(tok)
        if glue:
            if glue.endswith("ال") or glue.endswith("لل"):
                word = glue + word.removeprefix("ال")
            else:
                word = glue + word
            glue = ""
        out.append(word)
    if glue:
        out.append(glue.strip())
    return re.sub(r"\s+([؟?!.,،])", r"\1", " ".join(out)).strip()
