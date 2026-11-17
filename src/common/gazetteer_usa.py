"""Small place / demonym lists used by the OCR cleaner and by the gold-completion scripts.
General world knowledge only (no speech-specific content). Multi-word names use '_' for the space."""

COUNTRIES = """Afghanistan Albania Algeria Andorra Angola Argentina Armenia Australia Austria Azerbaijan Bahamas Bahrain Bangladesh Barbados
Belarus Belgium Belize Benin Bhutan Bolivia Bosnia Botswana Brazil Brunei Bulgaria Burkina_Faso Burma Burundi Cambodia Cameroon Canada
Chad Chile China Colombia Comoros Congo Costa_Rica Croatia Cuba Cyprus Czechoslovakia Czechia Denmark Djibouti Dominica Ecuador Egypt
El_Salvador Eritrea Estonia Ethiopia Fiji Finland France Gabon Gambia Georgia Germany Ghana Greece Grenada Guatemala Guinea Guyana Haiti
Honduras Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy Jamaica Japan Jordan Kazakhstan Kenya Kosovo Kuwait Kyrgyzstan Laos
Latvia Lebanon Lesotho Liberia Libya Liechtenstein Lithuania Luxembourg Macedonia Madagascar Malawi Malaysia Maldives Mali Malta Mauritania
Mauritius Mexico Moldova Monaco Mongolia Montenegro Morocco Mozambique Myanmar Namibia Nepal Netherlands Nicaragua Niger Nigeria Norway Oman
Pakistan Panama Paraguay Peru Philippines Poland Portugal Qatar Romania Rumania Russia Rwanda Senegal Serbia Seychelles Singapore Slovakia
Slovenia Somalia Spain Sudan Suriname Swaziland Sweden Switzerland Syria Taiwan Tajikistan Tanzania Thailand Togo Tonga Tunisia Turkey
Turkmenistan Uganda Ukraine Uruguay Uzbekistan Vanuatu Venezuela Vietnam Yemen Yugoslavia Zaire Zambia Zimbabwe Kampuchea Korea
Soviet_Union USSR Kashmir Tibet Palestine Hong_Kong Puerto_Rico Greenland Europe Asia Africa Antarctica Arctic Balkans Caribbean
Mideast Siberia Chechnya Kurdistan Punjab Bengal Sicily Sardinia Crete Hawaii Alaska""".split()

STATES = """Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois Indiana Iowa Kansas
Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New_Hampshire New_Jersey
New_Mexico New_York North_Carolina North_Dakota Ohio Oklahoma Oregon Pennsylvania Rhode_Island South_Carolina South_Dakota Tennessee Texas
Utah Vermont Virginia Washington West_Virginia Wisconsin Wyoming""".split()

STATE_CODES = """AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX
UT VT VA WA WV WI WY DC""".split()

CITIES = """Albany Albuquerque Anchorage Atlanta Austin Baltimore Baton_Rouge Birmingham Boise Boston Buffalo Charleston Charlotte Chicago
Cincinnati Cleveland Columbus Dallas Denver Detroit Honolulu Houston Indianapolis Jacksonville Kansas_City Las_Vegas Lexington Lincoln
Little_Rock Los_Angeles Louisville Memphis Miami Milwaukee Minneapolis Nashville New_Orleans Newark Norfolk Oakland Oklahoma_City Omaha
Orlando Philadelphia Phoenix Pittsburgh Portland Providence Raleigh Richmond Rochester Sacramento Salt_Lake_City San_Antonio San_Diego
San_Francisco San_Jose Santa_Fe Seattle Spokane St._Louis Tampa Toledo Tucson Tulsa Wichita Allentown Akron Dayton Pasadena Cambridge
Amsterdam Athens Baghdad Bangkok Beijing Beirut Belgrade Berlin Bern Bogota Brussels Bucharest Budapest Buenos_Aires Cairo Canberra Caracas
Copenhagen Damascus Dublin Geneva Hanoi Havana Helsinki Islamabad Istanbul Jakarta Jerusalem Kabul Kiev Lima London Lisbon Madrid Managua
Manila Mecca Montreal Moscow Nairobi Oslo Ottawa Paris Prague Pyongyang Quebec Riyadh Rome Santiago Seoul Shanghai Stockholm Sydney Taipei
Tehran Tokyo Toronto Tripoli Vienna Warsaw Zurich Tiananmen Gaza Kandahar Baghdad Mosul Aleppo Kuwait Havana Panama Lagos Accra Delhi
Mumbai Bombay Calcutta Karachi Lahore Dhaka Colombo Kathmandu""".split()

_ADJ = """American Afghan Albanian Algerian Argentine Argentinian Armenian Australian Austrian Azerbaijani Bahamian Bahraini Bangladeshi
Belarusian Belgian Bolivian Bosnian Brazilian British Bulgarian Burmese Cambodian Cameroonian Canadian Chilean Chinese Colombian Congolese
Cuban Cypriot Czech Danish Dominican Dutch Ecuadorian Egyptian Eritrean Estonian Ethiopian European Filipino Finnish French Georgian German
Ghanaian Greek Guatemalan Haitian Honduran Hungarian Icelandic Indian Indonesian Iranian Iraqi Irish Israeli Italian Jamaican Japanese
Jordanian Kazakh Kenyan Korean Kuwaiti Laotian Latvian Lebanese Liberian Libyan Lithuanian Macedonian Malaysian Maltese Mexican Moldovan
Mongolian Moroccan Mozambican Namibian Nepalese Nicaraguan Nigerian Norwegian Omani Pakistani Palestinian Panamanian Paraguayan Peruvian
Polish Portuguese Qatari Romanian Rumanian Russian Rwandan Salvadoran Saudi Senegalese Serbian Singaporean Slovak Slovenian Somali Spanish
Sudanese Swedish Swiss Syrian Taiwanese Tanzanian Thai Tunisian Turkish Ugandan Ukrainian Uruguayan Uzbek Venezuelan Vietnamese Yemeni
Yugoslav Zairian Zambian Zimbabwean Kampuchean Soviet Arab Kurdish Kashmiri Tibetan Welsh Scottish English African Asian Hispanic_none
Texan Californian Floridian Ohioan Virginian Pennsylvanian Hawaiian Alaskan Alabamian Arizonan Arkansan Coloradan Kansan Kentuckian
Louisianan Marylander Minnesotan Mississippian Missourian Montanan Nebraskan Nevadan Oklahoman Oregonian Tennessean Utahn Vermonter
Washingtonian Wisconsinite Wyomingite Iowan Hoosier Bostonian Chicagoan Angeleno New_Yorker New_Mexican Mainer Delawarean Michigander
Puerto_Rican""".replace("Hispanic_none","").split()
# plural / noun forms
_EXTRA = """Turks Kurds Arabs Britons Brits Frenchmen Frenchman Dutchmen Irishmen Englishmen Spaniards Swedes Danes Finns Poles Swiss Czechs Greeks
Thais Cypriots Soviets Kashmiris Basques Afghans Slovaks Slovenes Serbs Croats Bosnians Tibetans Welshmen Scots Scotsmen Laotians
Hmong Latinos""".split()

def demonym_forms():
    forms = set()
    for a in _ADJ:
        a = a.replace("_", " ")
        forms.add(a)
        if not a.endswith(("ese", "ish", "ch", "ss", "s", "sh")):
            forms.add(a + "s")
    for e in _EXTRA:
        forms.add(e.replace("_", " "))
    return forms

# demonyms that are also the name of a language: skipped only when the word is used AS the language
LANGUAGE_DEMONYMS = {"english", "spanish", "french", "german", "chinese", "japanese", "korean", "russian", "italian", "portuguese",
                     "greek", "swedish", "dutch", "polish", "vietnamese", "turkish", "arabic", "arab", "hebrew", "hindi", "thai",
                     "persian", "armenian", "czech", "danish", "finnish", "hungarian", "norwegian", "ukrainian", "navajo", "kurdish",
                     "irish", "welsh", "hawaiian", "cherokee", "latin"}
LANG_BEFORE = {"speak", "speaks", "spoke", "spoken", "speaking", "learn", "learns", "learning", "learned", "taught", "teach", "teaches",
               "teaching", "fluent", "bilingual", "translated", "translation", "interpreter", "in"}
LANG_AFTER = {"language", "languages", "speaking", "speaker", "speakers", "translation", "translations", "dialect", "classes", "class",
              "instruction", "proficiency", "literacy"}

def place_words(min_len=5):
    """single-word place names usable as OCR-correction targets"""
    out = set()
    for lst in (COUNTRIES, STATES, CITIES):
        for p in lst:
            for part in p.split("_"):
                if len(part) >= min_len:
                    out.add(part)
    out |= {d for d in demonym_forms() if " " not in d and len(d) >= min_len}
    return out
