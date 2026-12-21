"""Somali function words and web boilerplate excluded from the search index."""

SOMALI_STOPWORDS = """
oo ka iyo ay ku ee ah in u si ma la baa ayaa waxa waxaa waxay waxuu waxaan
waxaad waa waxaynu waxaynoo waxaanu isagoo iyagoo annagoo adigoo iyada isaga
annaga idinka adiga iyaga sidoo kale markii kadib dib hore maanta shalay berri
sida haddii lagu loogu aan taas tan kaas xitaa dhan walba kasta mid qof dad
dadka wax ayay ayuu ayayna ayaynu ayaynoo jira jirtay noqon doona doontaa
karo kara ayaan aad badan soo sii dul hoos kor hor dhex mar marta waxay
waxuu waxayna waxaanay ayay waxaad waxayda waxayga wuxuu waxay
isku isla ilaa illaa inta intii koodii keedii ka dib kadibna
inay kala uga yahay tahay yihiin looga aanu aanay laakiin ama yidhi
kii july khamiistii jimcihii axaddii isniin talaado arbaco khamiis jimco
sabti axad jannaayo febraayo maarso abriil maajo juun luulyo agoosto
sebtembar oktoobar nofembar diseembar january february march april may
june july august september october november december
""".split()

WEB_BOILERPLATE = """
read more posted posted-in online live com www http https html caasimada
caasimada-online xafiiska advertisement xayeysiis sawirro sawir daawo dhageyso
sii akhri la wadaag xigasho wararka read-more
""".split()

STOP_WORDS = sorted(set(SOMALI_STOPWORDS) | set(WEB_BOILERPLATE))
