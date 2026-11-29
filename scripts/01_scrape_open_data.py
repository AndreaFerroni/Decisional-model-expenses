#!/usr/bin/env python3
"""Open-data scraper & merchant registry builder (15 Macro x 53 Micro).

Sources:
1. OpenStreetMap Name Suggestion Index (NSI) via jsDelivr CDN
2. MIMIT Open Data (anagrafica impianti carburanti attivi) + ISTAT Comuni enrichment
3. Curated high-frequency IT & EU catalog ensuring 100% coverage of all 53 micro-categories

Outputs:
- data/merchants_registry.json
- data/italian_locations.json

Uses Python >= 3.10 standard library only.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import io
import json
import logging
from pathlib import Path
import random
import re
import socket
import time
import unicodedata
import urllib.error
import urllib.request
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(message)s",
)
logger = logging.getLogger("scrape_open_data")

NSI_URL = "https://cdn.jsdelivr.net/npm/name-suggestion-index@latest/dist/nsi.min.json"
MIMIT_URL = "https://www.mimit.gov.it/images/exportCSV/anagrafica_impianti_attivi.csv"
ISTAT_COMUNI_URL = (
    "https://www.istat.it/storage/codici-unita-amministrative/"
    "Elenco-comuni-italiani.csv"
)

# Canonical 15 Macro x 53 Micro taxonomy
CANONICAL_TAXONOMY: dict[str, list[str]] = {
    "food_dining": [
        "food_groceries",
        "food_restaurants",
        "food_bars_cafes",
        "food_delivery",
    ],
    "home_utilities": [
        "home_rent_mortgage",
        "home_energy_gas",
        "home_water_waste",
        "home_internet_phone",
        "home_maintenance_diy",
        "home_condo_fees",
    ],
    "transport_mobility": [
        "transport_fuel_ev",
        "transport_public_transit",
        "transport_toll_parking",
        "transport_ride_sharing",
        "transport_vehicle_insurance_tax",
    ],
    "shopping_goods": [
        "shopping_clothing_shoes",
        "shopping_electronics",
        "shopping_home_furniture",
        "shopping_general_marketplace",
    ],
    "health_personal_care": [
        "health_pharmacy",
        "health_medical_visits",
        "health_dentist_optics",
        "health_personal_grooming",
    ],
    "leisure_entertainment": [
        "leisure_streaming_subscriptions",
        "leisure_cinema_theatre_events",
        "leisure_books_culture",
        "leisure_gaming",
    ],
    "sport_fitness": [
        "sport_gym_memberships",
        "sport_equipment_wear",
        "sport_wellness_spa",
    ],
    "travel_vacation": [
        "travel_flights",
        "travel_lodging",
        "travel_car_rental",
        "travel_attractions_tours",
    ],
    "family_pets": [
        "family_education_school",
        "family_baby_toys",
        "family_pets_care",
    ],
    "financial_banking": [
        "financial_bank_fees",
        "financial_loans_installments",
        "financial_insurance_pension",
    ],
    "taxes_government": [
        "taxes_income_property",
        "taxes_fines_penalties",
        "taxes_public_services",
    ],
    "work_education_tech": [
        "work_courses_training",
        "work_software_saas",
        "work_office_coworking",
    ],
    "gifts_donations": [
        "gifts_personal",
        "gifts_charity_ngos",
    ],
    "personal_vices": [
        "vices_tobacco",
        "vices_lottery_betting",
    ],
    "income_inflow": [
        "income_salary",
        "income_refunds_cashback",
        "income_resale_secondhand",
    ],
}

ALL_MICRO_IDS: list[str] = [
    micro for micros in CANONICAL_TAXONOMY.values() for micro in micros
]

# European ISO-3166-1 alpha-2 codes + NSI region aliases ("fx" = metropolitan France)
EU_COUNTRY_CODES: set[str] = {
    "eu", "fr", "fx", "de", "es", "gb", "uk", "ch", "at", "nl", "be", "pt",
    "pl", "ie", "se", "dk", "no", "fi", "gr", "cz", "hu", "ro", "hr", "si",
    "sk", "bg", "lu", "lt", "lv", "ee", "mt", "cy", "mc", "sm", "va", "li",
    "is", "ad",
}

# Mapping of (NSI tree, "osm_key/osm_value") -> micro_category_id (150+ rules)
# Splitting by NSI tree avoids pulling municipal infrastructure (e.g. power poles,
# public school districts, advertising totems) into consumer merchant lists.
OSM_BRAND_TO_MICRO: dict[str, str] = {
    # 1. food_dining
    "shop/supermarket": "food_groceries",
    "shop/convenience": "food_groceries",
    "shop/bakery": "food_groceries",
    "shop/butcher": "food_groceries",
    "shop/greengrocer": "food_groceries",
    "shop/deli": "food_groceries",
    "shop/cheese": "food_groceries",
    "shop/dairy": "food_groceries",
    "shop/seafood": "food_groceries",
    "shop/frozen_food": "food_groceries",
    "shop/health_food": "food_groceries",
    "shop/alcohol": "food_groceries",
    "shop/beverages": "food_groceries",
    "shop/wine": "food_groceries",
    "shop/spices": "food_groceries",
    "shop/nuts": "food_groceries",
    "shop/tea": "food_groceries",
    "shop/coffee": "food_groceries",
    "shop/chocolate": "food_groceries",
    "shop/confectionery": "food_groceries",
    "shop/wholesale": "food_groceries",
    "shop/outpost": "food_groceries",
    "amenity/food_sharing": "food_groceries",
    "amenity/restaurant": "food_restaurants",
    "amenity/cafe": "food_bars_cafes",
    "amenity/bar": "food_bars_cafes",
    "amenity/pub": "food_bars_cafes",
    "amenity/fast_food": "food_bars_cafes",
    "amenity/ice_cream": "food_bars_cafes",
    "shop/pastry": "food_bars_cafes",
    "amenity/internet_cafe": "food_bars_cafes",
    # 2. home_utilities
    "office/energy_supplier": "home_energy_gas",
    "shop/gas": "home_energy_gas",
    "office/water_utility": "home_water_waste",
    "shop/telecommunication": "home_internet_phone",
    "office/telecommunication": "home_internet_phone",
    "shop/mobile_phone": "home_internet_phone",
    "shop/doityourself": "home_maintenance_diy",
    "shop/hardware": "home_maintenance_diy",
    "shop/garden_centre": "home_maintenance_diy",
    "shop/paint": "home_maintenance_diy",
    "shop/tiles": "home_maintenance_diy",
    "shop/flooring": "home_maintenance_diy",
    "shop/doors": "home_maintenance_diy",
    "shop/bathroom_furnishing": "home_maintenance_diy",
    "shop/lighting": "home_maintenance_diy",
    "shop/locksmith": "home_maintenance_diy",
    "shop/tool_hire": "home_maintenance_diy",
    "shop/power_tools": "home_maintenance_diy",
    "shop/electrical": "home_maintenance_diy",
    "shop/pest_control": "home_maintenance_diy",
    "shop/dry_cleaning": "home_maintenance_diy",
    "shop/laundry": "home_maintenance_diy",
    "craft/plumber": "home_maintenance_diy",
    "craft/electrician": "home_maintenance_diy",
    "craft/carpenter": "home_maintenance_diy",
    "craft/glaziery": "home_maintenance_diy",
    "craft/window_construction": "home_maintenance_diy",
    "craft/cleaning": "home_maintenance_diy",
    # 3. transport_mobility
    "amenity/fuel": "transport_fuel_ev",
    "waterway/fuel": "transport_fuel_ev",
    "amenity/charging_station": "transport_fuel_ev",
    "man_made/charge_point": "transport_fuel_ev",
    "highway/services": "transport_fuel_ev",
    "amenity/parking": "transport_toll_parking",
    "amenity/car_sharing": "transport_ride_sharing",
    "amenity/bicycle_rental": "transport_ride_sharing",
    "amenity/vehicle_inspection": "transport_vehicle_insurance_tax",
    "amenity/car_wash": "transport_vehicle_insurance_tax",
    "shop/car_repair": "transport_vehicle_insurance_tax",
    "shop/tyres": "transport_vehicle_insurance_tax",
    "shop/car_parts": "transport_vehicle_insurance_tax",
    "shop/motorcycle_repair": "transport_vehicle_insurance_tax",
    # 4. shopping_goods
    "shop/clothes": "shopping_clothing_shoes",
    "shop/shoes": "shopping_clothing_shoes",
    "shop/fashion_accessories": "shopping_clothing_shoes",
    "shop/bag": "shopping_clothing_shoes",
    "shop/leather": "shopping_clothing_shoes",
    "shop/tailor": "shopping_clothing_shoes",
    "shop/fabric": "shopping_clothing_shoes",
    "shop/electronics": "shopping_electronics",
    "shop/computer": "shopping_electronics",
    "shop/appliance": "shopping_electronics",
    "shop/hifi": "shopping_electronics",
    "shop/camera": "shopping_electronics",
    "shop/mobile_phone_accessories": "shopping_electronics",
    "shop/vacuum_cleaner": "shopping_electronics",
    "shop/photo": "shopping_electronics",
    "craft/electronics_repair": "shopping_electronics",
    "shop/furniture": "shopping_home_furniture",
    "shop/interior_decoration": "shopping_home_furniture",
    "shop/houseware": "shopping_home_furniture",
    "shop/bed": "shopping_home_furniture",
    "shop/carpet": "shopping_home_furniture",
    "shop/curtain": "shopping_home_furniture",
    "shop/kitchen": "shopping_home_furniture",
    "shop/household_linen": "shopping_home_furniture",
    "shop/window_blind": "shopping_home_furniture",
    "shop/candles": "shopping_home_furniture",
    "shop/pottery": "shopping_home_furniture",
    "shop/frame": "shopping_home_furniture",
    "shop/department_store": "shopping_general_marketplace",
    "shop/variety_store": "shopping_general_marketplace",
    "shop/mall": "shopping_general_marketplace",
    "shop/general": "shopping_general_marketplace",
    "shop/catalogue": "shopping_general_marketplace",
    "shop/second_hand": "shopping_general_marketplace",
    # 5. health_personal_care
    "amenity/pharmacy": "health_pharmacy",
    "shop/herbalist": "health_pharmacy",
    "shop/nutrition_supplements": "health_pharmacy",
    "shop/medical_supply": "health_pharmacy",
    "amenity/doctors": "health_medical_visits",
    "amenity/clinic": "health_medical_visits",
    "amenity/hospital": "health_medical_visits",
    "healthcare/laboratory": "health_medical_visits",
    "healthcare/physiotherapist": "health_medical_visits",
    "healthcare/alternative": "health_medical_visits",
    "healthcare/audiologist": "health_medical_visits",
    "healthcare/counselling": "health_medical_visits",
    "healthcare/sample_collection": "health_medical_visits",
    "shop/hearing_aids": "health_medical_visits",
    "amenity/dentist": "health_dentist_optics",
    "shop/optician": "health_dentist_optics",
    "shop/hairdresser": "health_personal_grooming",
    "shop/beauty": "health_personal_grooming",
    "shop/cosmetics": "health_personal_grooming",
    "shop/perfumery": "health_personal_grooming",
    "shop/chemist": "health_personal_grooming",
    "shop/hairdresser_supply": "health_personal_grooming",
    # 6. leisure_entertainment
    "amenity/cinema": "leisure_cinema_theatre_events",
    "amenity/theatre": "leisure_cinema_theatre_events",
    "shop/ticket": "leisure_cinema_theatre_events",
    "leisure/bowling_alley": "leisure_cinema_theatre_events",
    "leisure/escape_game": "leisure_cinema_theatre_events",
    "leisure/amusement_arcade": "leisure_cinema_theatre_events",
    "amenity/karaoke_box": "leisure_cinema_theatre_events",
    "leisure/dance": "leisure_cinema_theatre_events",
    "shop/books": "leisure_books_culture",
    "shop/newsagent": "leisure_books_culture",
    "shop/music": "leisure_books_culture",
    "shop/musical_instrument": "leisure_books_culture",
    "amenity/library": "leisure_books_culture",
    "shop/art": "leisure_books_culture",
    "shop/craft": "leisure_books_culture",
    "shop/video_games": "leisure_gaming",
    "shop/games": "leisure_gaming",
    "shop/anime": "leisure_gaming",
    "shop/model": "leisure_gaming",
    # 7. sport_fitness
    "leisure/fitness_centre": "sport_gym_memberships",
    "leisure/sports_centre": "sport_gym_memberships",
    "shop/sports": "sport_equipment_wear",
    "shop/bicycle": "sport_equipment_wear",
    "shop/outdoor": "sport_equipment_wear",
    "shop/fishing": "sport_equipment_wear",
    "shop/swimming_pool": "sport_equipment_wear",
    "leisure/spa": "sport_wellness_spa",
    "shop/massage": "sport_wellness_spa",
    # 8. travel_vacation
    "tourism/hotel": "travel_lodging",
    "tourism/motel": "travel_lodging",
    "tourism/hostel": "travel_lodging",
    "tourism/caravan_site": "travel_lodging",
    "amenity/car_rental": "travel_car_rental",
    "amenity/motorcycle_rental": "travel_car_rental",
    "shop/rental": "travel_car_rental",
    "tourism/theme_park": "travel_attractions_tours",
    "tourism/museum": "travel_attractions_tours",
    "tourism/attraction": "travel_attractions_tours",
    "shop/travel_agency": "travel_attractions_tours",
    "leisure/trampoline_park": "travel_attractions_tours",
    "leisure/miniature_golf": "travel_attractions_tours",
    # 9. family_pets
    "amenity/kindergarten": "family_education_school",
    "amenity/childcare": "family_education_school",
    "amenity/school": "family_education_school",
    "amenity/language_school": "family_education_school",
    "amenity/music_school": "family_education_school",
    "amenity/prep_school": "family_education_school",
    "amenity/college": "family_education_school",
    "amenity/university": "family_education_school",
    "amenity/driving_school": "family_education_school",
    "shop/toys": "family_baby_toys",
    "shop/baby_goods": "family_baby_toys",
    "shop/pet": "family_pets_care",
    "amenity/veterinary": "family_pets_care",
    "amenity/animal_boarding": "family_pets_care",
    "amenity/animal_shelter": "family_pets_care",
    # 10. financial_banking
    "amenity/bank": "financial_bank_fees",
    "amenity/atm": "financial_bank_fees",
    "amenity/bureau_de_change": "financial_bank_fees",
    "amenity/money_transfer": "financial_bank_fees",
    "amenity/payment_centre": "financial_bank_fees",
    "office/financial": "financial_bank_fees",
    "office/financial_advisor": "financial_bank_fees",
    "office/mortgage": "financial_loans_installments",
    "shop/money_lender": "financial_loans_installments",
    "shop/pawnbroker": "financial_loans_installments",
    "office/insurance": "financial_insurance_pension",
    "office/insurance_adjuster": "financial_insurance_pension",
    # 11. taxes_government
    "office/tax_advisor": "taxes_public_services",
    "office/accountant": "taxes_public_services",
    "office/government": "taxes_public_services",
    # 12. work_education_tech
    "amenity/training": "work_courses_training",
    "office/coworking": "work_office_coworking",
    "shop/stationery": "work_office_coworking",
    "shop/copyshop": "work_office_coworking",
    "shop/printer_ink": "work_office_coworking",
    "office/consulting": "work_office_coworking",
    "office/it": "work_office_coworking",
    # 13. gifts_donations
    "shop/gift": "gifts_personal",
    "shop/florist": "gifts_personal",
    "shop/jewelry": "gifts_personal",
    "shop/watches": "gifts_personal",
    "shop/party": "gifts_personal",
    "shop/charity": "gifts_charity_ngos",
    # 14. personal_vices
    "shop/tobacco": "vices_tobacco",
    "shop/e-cigarette": "vices_tobacco",
    "shop/cannabis": "vices_tobacco",
    "shop/bookmaker": "vices_lottery_betting",
    "shop/lottery": "vices_lottery_betting",
    "amenity/gambling": "vices_lottery_betting",
    "amenity/casino": "vices_lottery_betting",
    "leisure/adult_gaming_centre": "vices_lottery_betting",
}

OSM_OPERATOR_TO_MICRO: dict[str, str] = {
    "office/energy_supplier": "home_energy_gas",
    "office/water_utility": "home_water_waste",
    "shop/mobile_phone": "home_internet_phone",
    "amenity/charging_station": "transport_fuel_ev",
    "man_made/charge_point": "transport_fuel_ev",
    "amenity/parking": "transport_toll_parking",
    "barrier/toll_booth": "transport_toll_parking",
    "highway/toll_gantry": "transport_toll_parking",
    "amenity/car_sharing": "transport_ride_sharing",
    "shop/mall": "shopping_general_marketplace",
    "amenity/hospital": "health_medical_visits",
    "amenity/clinic": "health_medical_visits",
    "amenity/doctors": "health_medical_visits",
    "amenity/veterinary": "family_pets_care",
    "amenity/post_office": "taxes_public_services",
    "shop/charity": "gifts_charity_ngos",
    "shop/bookmaker": "vices_lottery_betting",
    "amenity/pub": "food_bars_cafes",
    "tourism/camp_site": "travel_lodging",
}

OSM_TRANSIT_TO_MICRO: dict[str, str] = {
    "route/train": "transport_public_transit",
    "route/subway": "transport_public_transit",
    "route/bus": "transport_public_transit",
    "route/tram": "transport_public_transit",
    "route/trolleybus": "transport_public_transit",
    "route/light_rail": "transport_public_transit",
    "route/ferry": "transport_public_transit",
    "amenity/ferry_terminal": "transport_public_transit",
}

# Supermarkets/retailers that appear in NSI charging_station/post_office/car_wash operators
CHARGING_EXCLUDE_RETAILERS: set[str] = {
    "aldi", "coop", "lidl", "ikea", "carrefour", "esselunga", "conad",
    "kaufland", "rewe", "edeka", "tesco", "mcdonald's", "burger king",
    "decathlon", "leroy merlin", "auchan", "penny", "intermarché",
    "leclerc", "asda", "sainsbury's", "morrisons", "waitrose", "obi",
    "hornbach", "bauhaus", "globus", "netto", "famila", "billa",
    "mace", "volg", "spar", "orlen", "shell", "esso", "aral", "bp",
    "circle k", "totalenergies", "dhl", "deutsche post",
}

NON_PUBLIC_SERVICE_POST_OPERATORS: set[str] = {
    "edeka", "mace", "volg", "rewe", "lidl", "aldi", "coop", "spar",
    "carrefour", "tesco", "sainsbury's", "asda", "kaufland", "orlen",
    "dhl", "gls", "hermes", "chronopost", "dpd", "inpost", "mrw",
    "fancourier", "cargus", "mail boxes etc.", "postbank",
}

# Global ("001") NSI brands that genuinely operate across Italy/Europe
# (prevents importing US/LatAm/Asia-only chains like Wawa, Marrybrown, Jollibee, 76).
GLOBAL_RELEVANT_BRANDS: set[str] = {
    # Groceries & Food
    "carrefour", "carrefour market", "lidl", "eataly", "spar", "intermarché",
    "amazon fresh", "tesco", "costcutter", "dia market", "m&s foodhall",
    "m&s simply food", "metro", "costco", "nespresso", "venchi", "lindt",
    "godiva", "leonidas", "haribo", "laderach", "läderach",
    # Restaurants, Bars, Cafes, Fast Food
    "mcdonald's", "mccafé", "burger king", "kfc", "domino's", "pizza hut",
    "subway", "starbucks", "starbucks reserve", "dunkin'", "krispy kreme",
    "five guys", "chipotle", "cinnabon", "auntie anne's", "hard rock cafe",
    "tgi fridays", "vapiano", "wagamama", "nobu", "loving hut",
    "costa", "costa drive thru", "lavazza", "caffè pascucci", "segafredo",
    "illy", "le pain quotidien", "joe & the juice", "el&n", "% arabica",
    "coffeeshop company", "coffee republic", "haagen-dazs", "häagen-dazs",
    "baskin-robbins", "ben & jerry's", "amo gelato", "venchi", "paul",
    # Fuel & EV
    "agip", "esso", "esso express", "ip", "bp", "shell", "total", "totalenergies",
    "gulf", "q8", "tamoil", "beyfin", "lukoil", "mol", "neste", "jet",
    "circle k", "air liquide", "ionity", "tesla supercharger", "fastned",
    # Clothing, Shoes, Luxury, Accessories
    "zara", "zara home", "h&m", "h&m home", "bershka", "pull&bear", "stradivarius",
    "massimo dutti", "oysho", "mango", "uniqlo", "primark", "cos", "& other stories",
    "arket", "weekday", "monki", "nike", "adidas", "adidas originals", "puma",
    "reebok", "under armour", "new balance", "asics", "converse", "vans",
    "foot locker", "kids foot locker", "house of hoops", "aw lab", "jd sports",
    "timberland", "dr. martens", "birkenstock", "crocs", "ecco", "geox", "bata",
    "camper", "deichmann", "clarks", "aldo", "bally", "golden goose", "jimmy choo",
    "calvin klein", "tommy hilfiger", "levi's", "guess", "diesel", "armani exchange",
    "emporio armani", "giorgio armani", "boggi milano", "brooks brothers",
    "ralph lauren", "polo ralph lauren", "lacoste", "hugo boss", "boss",
    "michael kors", "kate spade", "coach", "furla", "pinko", "liu jo",
    "twin-set", "max mara", "cos", "benetton", "united colors of benetton",
    "sisley", "ovs", "intimissimi", "calzedonia", "tezenis", "falconeri",
    "gucci", "prada", "miu miu", "versace", "dolce & gabbana", "valentino",
    "bottega veneta", "balenciaga", "alexander mcqueen", "saint laurent",
    "louis vuitton", "christian dior", "dior", "chanel", "hermès", "cartier",
    "tiffany & company", "tiffany & co.", "bulgari", "bvlgari", "buccellati",
    "swarovski", "pandora", "thomas sabo", "tous", "bijou brigitte",
    "apm monaco", "messika", "chaumet", "dinh van", "agatha", "rolex",
    "omega", "swatch", "tissot", "longines", "tag heuer", "breitling",
    "panerai", "tudor", "patek philippe", "audemars piguet", "jaeger-lecoultre",
    "iwc", "baume & mercier", "fossil", "seiko", "samsonite", "rimowa", "tumi",
    "napapijri", "the north face", "patagonia", "columbia", "salomon",
    "moncler", "stone island", "barbour", "superdry", "american vintage",
    "ba&sh", "sandro", "maje", "the kooples", "zadig & voltaire", "a.p.c.",
    "agent provocateur", "aubade", "triumph", "wolford", "falke",
    "brandy melville", "scotch & soda", "g-star raw", "jack & jones",
    "vero moda", "only", "selected", "desigual", "bimba y lola",
    # Electronics, Home, DIY, Sports, Toys, Optics, Cosmetics
    "apple", "apple store", "samsung", "sony", "sony centre", "lg", "bosch",
    "miele", "euronics", "expert", "mediaworld", "mediamarkt", "bose",
    "bang & olufsen", "dyson", "nintendo", "microsoft", "xiaomi", "huawei",
    "leroy merlin", "b&q", "ikea", "jysk", "kartell", "natuzzi",
    "poltrona frau", "boconcept", "ligne roset", "roche bobois", "muji",
    "flying tiger copenhagen", "normal", "action", "miniso", "dufry",
    "world duty free", "nuance",
    "decathlon", "intersport", "sports direct", "specialized", "trek", "giant",
    "sephora", "lush", "kiko milano", "pupa milano", "l'occitane",
    "the body shop", "yves rocher", "mac cosmetics", "kiehl's", "rituals",
    "bath & body works", "aesop", "nyx", "bobbi brown", "shiseido", "sabon",
    "inglot", "itstyle", "avon", "oriflame",
    "sunglass hut", "specsavers", "vision express", "opticalia", "oliver peoples",
    "ray-ban", "lego", "whsmith",
    # Hotels, Car Rental, Banks, Logistics
    "best western", "best western plus", "best western premier",
    "bw premier collection", "bw signature collection", "ac hotel", "adagio",
    "aloft", "autograph collection", "belmond", "campanile", "club med",
    "courtyard", "crowne plaza", "curio collection by hilton", "design hotels",
    "doubletree", "easyhotel", "fairmont", "four points by sheraton",
    "four seasons", "hilton", "hilton garden inn", "holiday inn",
    "holiday inn express", "ibis", "ibis budget", "ibis styles",
    "intercontinental", "jw marriott", "kempinski", "le méridien",
    "mandarin oriental", "marriott", "mercure", "moxy", "nh hotels",
    "nh collection", "novotel", "park inn", "pullman", "radisson",
    "radisson blu", "renaissance", "residence inn", "ritz-carlton",
    "sheraton", "sofitel", "st. regis", "staybridge suites", "the luxury collection",
    "w hotels", "waldorf astoria", "westin", "wyndham",
    "avis", "budget", "enterprise", "europcar", "green motion", "hertz",
    "sixt", "alamo", "thrifty", "ada",
    "axa", "banco santander", "barclays", "bbva", "caisse d'épargne",
    "citibank", "crédit mutuel", "deutsche bank", "hsbc", "ing",
    "société générale", "western union", "moneygram", "ria", "travelex",
    "mapfre", "allianz", "generali", "zurich", "dhl", "ups", "fedex", "gls",
    "amazon hub locker", "amazon locker",
}

# Curated IT & EU High-Frequency Catalog ensuring 100% coverage of all 53 micro-categories
CURATED_CATALOG: dict[str, dict[str, list[str]]] = {
    "food_groceries": {
        "IT": [
            "Esselunga", "Conad", "Conad City", "Conad Superstore", "Coop",
            "Ipercoop", "Coop.fi", "Lidl", "Carrefour", "Carrefour Express",
            "Carrefour Market", "EuroSpin", "MD", "Penny Market", "Aldi",
            "Pam Panorama", "Pam Local", "Despar", "Eurospar", "Interspar",
            "Famila", "A&O", "Tigros", "Iper La Grande I", "Iperal",
            "Unes", "U2 Supermercato", "Il Gigante", "Bennet", "Decò",
            "Crai", "Sigma", "Sisa", "Dok", "Sole365", "Pewex", "CTS",
            "Todis", "Tuodì", "Dpiù", "In's Mercato", "Ekom", "Gulliver",
            "Poli", "Supermercati Visotto", "Alì Supermercati", "Alìper",
            "NaturaSì", "Eataly", "IperTosano", "Martinelli",
            "Basko", "Gros Cidac", "Italmark", "Migross", "Rossetto",
            "Maxi Di", "Conè", "Coal", "Oasi", "Tigre", "Emisfero",
            "Panificio Artigianale", "Macelleria Equina", "Fruttivendolo Rionale",
            "Pescheria del Porto", "Caseificio Sociale", "Salumeria Gastronomia",
        ],
        "EU": [
            "Tesco", "Sainsbury's", "Asda", "Morrisons", "Waitrose", "M&S Food",
            "Iceland", "Ocado", "REWE", "EDEKA", "Kaufland", "Aldi Nord",
            "Aldi Süd", "Netto Marken-Discount", "Penny", "Alnatura", "Tegut",
            "E.Leclerc", "Intermarché", "Auchan", "Système U", "Super U",
            "Monoprix", "Franprix", "Picard Surgelés", "Biocoop", "Grand Frais",
            "Mercadona", "Dia", "Eroski", "Consum", "Caprabo", "Bonpreu",
            "Albert Heijn", "Jumbo", "Plus Supermarkt", "Dirk", "Delhaize", "Colruyt",
            "Billa", "Hofer", "Migros", "Denner", "Biedronka", "Żabka",
            "Pingo Doce", "Continente", "ICA", "Systembolaget", "Sklavenitis",
            "SPAR Food & Fuel",
        ],
    },
    "food_restaurants": {
        "IT": [
            "Osteria da Mario", "Trattoria Romana", "Pizzeria Bella Napoli",
            "Rossopomodoro", "Old Wild West", "Roadhouse Restaurant",
            "Wiener Haus", "America Graffiti", "Sorbillo Pizzeria",
            "Da Michele Pizzeria", "Pizzium", "Berberè Pizzeria", "Fra Diavolo",
            "Alice Pizza", "Spontini", "Miscusi", "Signorvino", "Obicà Mozzarella Bar",
            "Panino Giusto", "Pescaria", "Temakinho", "Sushiko", "Kaisen Sushi",
            "Zushi", "Nima Sushi", "Shi's", "I Love Poke", "Poke House",
            "La Piadineria", "Ristorante Da Gennaro", "Trattoria Toscana",
            "Ristorante Pizzeria Il Faro", "Ristorante Giapponese Hana",
            "Ristorante Cinese Dragone", "Ristorante Indiano Taj Mahal",
            "Enoteca con Cucina", "Agriturismo La Quercia", "Bistrot Centrale",
        ],
        "EU": [
            "Wagamama", "Nando's", "PizzaExpress", "Dishoom", "Prezzo",
            "Côte Brasserie", "Zizzi", "ASK Italian", "Honest Burgers",
            "Vapiano", "L'Osteria", "Block House", "Hans im Glück",
            "Peter Pane", "Big Mamma Group", "Bouillon Chartier", "Hippopotamus",
            "Buffalo Grill", "La Tagliatella", "100 Montaditos", "VIPS",
            "Ginos", "Goiko", "TGB The Good Burger", "Sushi Shop",
            "Eurest", "Akakiko",
        ],
    },
    "food_bars_cafes": {
        "IT": [
            "McDonald's", "Burger King", "KFC", "Starbucks", "Autogrill",
            "MyChef", "Chef Express", "Spizzico", "Bar Centrale", "Bar Tabacchi",
            "Caffè Vergnano", "Caffè Lavazza", "Illy Caffè", "Segafredo Zanetti",
            "Pasticceria Marchesi", "Pasticceria San Carlo", "Iginio Massari Alta Pasticceria",
            "Venchi Cioccolato e Gelato", "Grom Gelateria", "Amorino",
            "Cioccolatitaliani", "Kebhouze", "Billy Tacos", "Flower Burger",
            "Bacio Nero", "12oz Coffee Joint", "Torrefazione Artigianale",
            "Bar Stazione", "Gelateria Artigianale", "Birreria Artigianale",
            "Pub Irish Corner", "Caffè del Teatro", "Piadineria Artigianale",
            "Trinacria Vending",
        ],
        "EU": [
            "Pret a Manger", "Costa Coffee", "Caffè Nero", "Greggs", "Leon",
            "Paul Boulangerie", "Brioche Dorée", "La Croissanterie", "Quick",
            "Wetherspoon", "Starbucks Coffee", "Joe & The Juice", "Espresso House",
            "Dean & David", "Backwerk", "Kamps", "Ditsch", "Nordsee",
            "Yorma's", "Tchibo", "Pans & Company", "Rodilla", "Dunkin'",
            "Five Guys", "Domino's Pizza", "Taco Bell", "Popeyes",
            "cafe+co", "Coffeeshop Company", "Burgerista",
        ],
    },
    "food_delivery": {
        "IT": [
            "Deliveroo", "Deliveroo Italia", "Just Eat", "Just Eat Italy",
            "Glovo", "Glovo Italia", "Uber Eats", "Alfonsino", "Too Good To Go",
            "Cortilia", "Everli", "Cosaporto", "SocialFood", "Macai", "Getir",
            "Flink", "Carrefour Now Delivery", "Esselunga a Casa", "EasyCoop",
            "Gorillas", "Zampolu Delivery", "MyMenu", "Mymenu Delivery",
            "Deliveroo Plus", "Glovo Prime", "Uber One Eats",
        ],
        "EU": [
            "Wolt", "Bolt Food", "Lieferando", "Takeaway.com", "Thuisbezorgd.nl",
            "Pyszne.pl", "Foodpanda", "Foodora", "Flink", "Picnic", "Getir",
            "Gorillas", "Gopuff", "HelloFresh", "Gousto", "Marley Spoon",
            "Too Good To Go", "Just Eat Takeaway", "Stuart Delivery",
        ],
    },
    "home_rent_mortgage": {
        "IT": [
            "Canone Affitto Mensile", "Canone di Locazione", "Affitto Appartamento",
            "Bonifico Affitto Casa", "Rata Mutuo Prima Casa", "Addebito Mutuo Casa",
            "Mutuo Intesa Sanpaolo", "Mutuo UniCredit", "Mutuo Credit Agricole",
            "Mutuo BPER Banca", "Mutuo Banco BPM", "Mutuo ING Arancio",
            "Mutuo Fineco", "Mutuo BNL BNP Paribas", "Mutuo Monte dei Paschi",
            "Mutuo Credem", "Mutuo Webank", "Mutuo CheBanca Mediobanca Premier",
            "DoveVivo", "Joivy Coliving", "Spotahome", "Uniplaces",
            "HousingAnywhere", "Camplus Apartments", "CX Campus Residence",
            "Immobiliare.it Affitti", "Tecnocasa Locazioni", "Gabetti Affitti",
            "Cedolare Secca Canone", "Deposito Cauzionale Affitto",
        ],
        "EU": [
            "Vonovia", "Deutsche Wohnen", "LEG Immobilien", "TAG Immobilien",
            "Akelius", "Heimstaden", "Covivio", "Aroundtown", "Grand City Properties",
            "Kojamo", "Balder", "Icade", "Nexity Locatif", "Foncia Location",
            "Spotahome", "HousingAnywhere", "Uniplaces", "Rightmove Rent",
            "Zoopla Lettings", "Nationwide Mortgage", "Halifax Mortgage",
            "Lloyds Mortgage", "Santander Mortgage", "ING Hypotheek",
            "Rabobank Hypotheek", "BNP Paribas Immobilier",
        ],
    },
    "home_energy_gas": {
        "IT": [
            "Enel Energia", "Servizio Elettrico Nazionale", "Eni Plenitude",
            "A2A Energia", "Edison Energia", "Iren Luce Gas e Servizi",
            "Hera Comm", "Sorgenia", "NeN Energia", "Octopus Energy Italia",
            "Acea Energia", "Illumia", "Dolomiti Energia", "Alperia",
            "Estra Energie", "Pulsee Luce e Gas", "E.ON Energia", "Engie Italia",
            "Axpo Italia", "Agsm Aim Energia", "Bluenergy Group", "Vivigas",
            "Gas Sales Energia", "Green Network Energy", "Repower Italia",
            "Iberdrola Italia", "Sinergas", "Ascopiave Energie", "Enegan",
            "Alleanza Luce & Gas", "Wekiwi", "Egea Commerciale",
            "Fornitura Pellet Riscaldamento", "GPL Riscaldamento Domestico",
        ],
        "EU": [
            "EDF", "TotalEnergies Électricité et Gaz", "Engie", "Vattenfall",
            "E.ON", "RWE", "EnBW", "LichtBlick", "Octopus Energy",
            "British Gas", "OVO Energy", "ScottishPower", "EDF Energy",
            "Iberdrola", "Endesa", "Naturgy", "Repsol Luz y Gas", "Holaluz",
            "Eneco", "Essent", "Nuon", "Tibber", "Luminus", "Wien Energie",
            "Verbund", "EKZ", "Axpo", "Fortum", "Ørsted", "PGE", "Tauron",
        ],
    },
    "home_water_waste": {
        "IT": [
            "Gruppo Hera Servizio Idrico", "Acquedotto Pugliese", "Veritas Venezia",
            "Acea Ato 2", "Acea Ato 5", "MM Servizio Idrico Milano",
            "Gruppo CAP", "CAP Holding", "SMAT Torino", "Iren Acqua",
            "Publiacqua Firenze", "Acque SpA", "BrianzAcque", "Uniacque Bergamo",
            "Padova Acque", "Acqua Novara VCO", "Gori Acqua", "Abbanoa Sardegna",
            "AMAP Palermo", "ETRA Servizio Idrico", "Alto Trevigiano Servizi",
            "Viveracqua", "Acquedotto del Fiora", "Gaia SpA", "CIIP Cicli Integrati",
            "AMSA Milano Rifiuti", "AMA Roma TARI", "Alia Servizi Ambientali",
            "Contarina SpA", "Asia Napoli", "TARI Tassa Rifiuti Comunale",
            "Consorzio di Bonifica", "Bolletta Idrica Integrata",
        ],
        "EU": [
            "Veolia Eau", "Suez Eau", "Eau de Paris", "SAUR",
            "Thames Water", "Severn Trent Water", "United Utilities",
            "Yorkshire Water", "Anglian Water", "Southern Water", "Scottish Water",
            "Canal de Isabel II", "Aqualia", "Aigües de Barcelona",
            "Berliner Wasserbetriebe", "Hamburg Wasser", "RheinEnergie Wasser",
            "Vitens", "Waternet", "Brabant Water", "De Watergroep", "Vivaqua",
            "Farys", "Pidpa", "Águas de Portugal", "EPAL",
        ],
    },
    "home_internet_phone": {
        "IT": [
            "TIM", "Telecom Italia", "Vodafone Italia", "Iliad Italia",
            "Fastweb", "WindTre", "Very Mobile", "ho. Mobile", "Kena Mobile",
            "PosteMobile", "CoopVoce", "Tiscali", "Eolo", "Linkem",
            "Sky Wifi", "Aruba Fibra", "Dimensione Fibra", "Pianeta Fibra",
            "Spusu Italia", "Lycamobile Italia", "Virgin Fibra", "1Mobile",
            "Optima Italia", "Sorgenia Fibra", "Enel Fibra", "Melita Italia",
            "Fastweb Casa", "Vodafone Casa Fibra", "TIM Unica",
        ],
        "EU": [
            "Orange", "SFR", "Bouygues Telecom", "Free", "Free Mobile",
            "Deutsche Telekom", "Vodafone", "O2", "1&1", "Congstar",
            "Movistar", "Telefónica", "MásMóvil", "Yoigo", "Digi", "Pepephone",
            "BT", "EE", "Three", "Sky Broadband", "Virgin Media", "TalkTalk",
            "Plusnet", "giffgaff", "KPN", "Odido", "Ziggo", "Proximus",
            "Telenet", "Swisscom", "Sunrise", "Salt", "A1 Telekom", "Drei",
            "MEO", "NOS", "Telia", "Telenor", "Play", "Plus Mobile PL", "Cosmote",
        ],
    },
    "home_maintenance_diy": {
        "IT": [
            "Leroy Merlin", "Tecnomat", "Bricoman", "OBI", "Bricocenter",
            "Bricofer", "Brico io", "BricoBravo", "Self Italia", "Würth Italia",
            "Viridea Garden", "Flover Garden", "Steflor", "Ferramenta Moderna",
            "Idraulica & Termoidraulica", "Elettricista Pronto Intervento",
            "Fabbro Apertura Porte", "Impresa Pulizie Domestiche",
            "Caldaia Assistenza Manutenzione", "Tinteggiatura e Ristrutturazioni",
            "Vetraio Artigiano", "Falegnameria Artigiana", "Giardinaggio e Potatura",
            "Lavanderia Tintoria", "Lava & Asciuga", "Calzolaio Chiavi",
        ],
        "EU": [
            "Hornbach", "Bauhaus", "Toom Baumarkt", "Hagebau", "Hellweg",
            "Globus Baumarkt", "Castorama", "Brico Dépôt", "Mr. Bricolage",
            "Weldom", "B&Q", "Screwfix", "Toolstation", "Wickes", "Homebase",
            "Gamma", "Praxis", "Karwei", "Hubo", "Brico", "Bauhaus España",
            "Obramat", "Clas Ohlson", "Biltema", "Byggmax", "Jula",
        ],
    },
    "home_condo_fees": {
        "IT": [
            "Spese Condominiali", "Rata Condominio", "Amministrazione Condominio",
            "Studio Amministrazioni Stabili", "Gestione Condominiale",
            "Quota Ordinaria Condominio", "Quota Straordinaria Condominio",
            "Riscaldamento Centralizzato Condominio", "Fondo Cassa Condominiale",
            "Supercondominio", "ANACI Amministrazione Stabili",
            "Gabetti Condominio", "CasaGestioni Condominio",
            "Condominio Residenziale", "Spese Portineria e Ascensore",
            "Pulizia Scale Condominiali", "Manutenzione Ascensore Condominio",
            "Riparto Spese Acqua Condominiale", "Consorzio Residenziale",
        ],
        "EU": [
            "Hausverwaltung", "WEG Hausgeld", "Wohngeld Verwaltung",
            "Syndic de Copropriété", "Foncia Copropriété", "Nexity Syndic",
            "Citya Immobilier Syndic", "Sergic Syndic", "Oralia Syndic",
            "VvE Bijdrage", "VvE Beheer", "Comunidad de Propietarios",
            "Administración de Fincas", "Property Management Service Charge",
            "Block Management Fee", "Estate Service Charge",
        ],
    },
    "transport_fuel_ev": {
        "IT": [
            "Eni Station", "Enilive", "Agip Eni", "Q8", "Q8 Easy", "IP",
            "API-IP", "Tamoil", "Esso", "Shell", "Europam", "Beyfin",
            "Vega Carburanti", "TotalEnergies", "Costantin", "Keropetrol",
            "Enercoop", "Conad Self Carburanti", "Carrefour Carburanti",
            "Enel X Way", "Be Charge", "Plenitude On The Road", "Ionity",
            "Tesla Supercharger", "Ewiva", "Atlante EV Charging", "A2A E-moving",
            "Duferco Energia EV", "Free To X", "Neogy", "Repower Charging",
            "Rifornimento IP Self",
        ],
        "EU": [
            "BP", "Shell", "TotalEnergies", "Esso", "Aral", "JET", "HEM",
            "Star Tankstellen", "Orlen", "Circle K", "OMV", "MOL", "Repsol",
            "Cepsa", "Galp", "Avia", "Q8", "Texaco", "Tango", "TinQ",
            "Fastned", "Ionity", "Allego", "ChargePoint", "Pod Point",
            "Gridserve", "EnBW mobility+", "EWE Go", "Mer EV Charging",
            "Turmöl", "Huber Petrol",
        ],
    },
    "transport_public_transit": {
        "IT": [
            "Trenitalia", "Frecciarossa", "Italo NTV", "Trenord",
            "ATM Milano", "ATAC Roma", "Cotral", "GTT Torino", "Gruppo Torinese Trasporti",
            "AMT Genova",
            "TPER Bologna", "ACTV Venezia", "EAV Ente Autonomo Volturno",
            "ANM Napoli", "Autolinee Toscane", "ATV Verona", "MOM Treviso",
            "SVT Vicenza", "Tiemme", "Start Romagna", "SETA Modena",
            "AMAT Palermo", "AMT Catania", "CTM Cagliari", "Brescia Mobilità",
            "ATB Bergamo", "ASF Autolinee", "SITA Sud", "FlixBus",
            "Itabus", "MarinoBus", "Terravision", "Malpensa Express",
            "Leonardo Express", "SNAV", "Tirrenia", "Grimaldi Lines",
            "Moby Lines", "Corsica Ferries", "Caronte & Tourist",
            "Liberty Lines", "Biglietteria Liberty Lines",
        ],
        "EU": [
            "Deutsche Bahn", "DB Bahn", "SNCF", "Oui.sncf", "TGV INOUI",
            "Ouigo", "Eurostar", "Thalys", "Renfe", "Iryo", "Alsa",
            "Transport for London", "TfL Oyster", "National Rail", "Trainline",
            "RATP", "Navigo", "BVG Berlin", "MVG München", "HVV Hamburg",
            "NS Nederlandse Spoorwegen", "OV-chipkaart", "GVB Amsterdam",
            "SNCB NMBS", "STIB MIVB", "De Lijn", "SBB CFF FFS", "ÖBB",
            "Wiener Linien", "TMB Barcelona", "Metro de Madrid", "PKP Intercity",
            "CP Comboios de Portugal", "SJ", "SL Stockholm", "VR Finland",
            "Salzburg Verkehr", "Dopravní podnik", "IDS JMK",
        ],
    },
    "transport_toll_parking": {
        "IT": [
            "Telepass", "UnipolMove", "MooneyGo", "EasyPark", "MyCicero",
            "Parkopedia", "Parclick", "Autostrade per l'Italia",
            "Milano Serravalle", "Autostrada del Brennero A22",
            "Tangenziale di Napoli", "Autostrada Pedemontana Lombarda",
            "Brebemi A35", "TEEM A58", "CAV Concessioni Autostradali Venete",
            "SATAP", "SALT Autostrade", "SAV Autostrade", "RAV Raccordo Valle d'Aosta",
            "Traforo Monte Bianco", "Traforo Frejus", "Traforo Gran San Bernardo",
            "APCOA Parking", "Saba Parcheggi", "Quick No Problem Parking",
            "Interparking Italia", "Best in Parking", "Strisce Blu Comune",
            "Parcheggio Aeroporto Malpensa", "Parcheggio Aeroporto Fiumicino",
        ],
        "EU": [
            "Vinci Autoroutes", "APRR", "Sanef", "Bip&Go", "Ulys",
            "Via Verde", "Via-T", "Bip&Drive", "ASFINAG", "ASFINAG Vignette",
            "Swiss Vignette", "e-tolls Poland", "Dartford Crossing", "M6 Toll",
            "London Congestion Charge", "ULEZ London", "Q-Park", "Indigo Park",
            "Effia", "APCOA Parking", "RingGo", "PayByPhone", "JustPark",
            "ParkNow", "Yellowbrick", "Parkmobile", "Contipark",
            "Flughafen Wien Parken", "Parkgarage", "Parkplatz",
        ],
    },
    "transport_ride_sharing": {
        "IT": [
            "Uber", "Uber Italia", "FreeNow", "itTaxi", "Wetaxi", "AppTaxi",
            "Radio Taxi 3570 Roma", "Radiotaxi 02 8585 Milano", "Taxi Blu 02 4040",
            "Cotabo Taxi Bologna", "Pronto Taxi 5737 Torino", "Taxi 4242 Firenze",
            "Lime", "Dott", "Tier", "Voi", "Bird", "Helbiz", "Cooltra",
            "Zig Zag Sharing", "Enjoy Eni", "Share Now", "Drivalia E+Share",
            "E-Vai Car Sharing", "Corrente Car Sharing", "BlaBlaCar",
            "BikeMi Milano", "Ridemi",
        ],
        "EU": [
            "Uber", "Bolt", "Cabify", "FreeNow", "G7 Taxi", "Heetch",
            "Addison Lee", "Gett", "Wheely", "Blacklane", "BlaBlaCar",
            "Miles Mobility", "Sixt Share", "Share Now", "Cambio CarSharing",
            "Greenwheels", "MyWheels", "Communauto", "Zipcar", "Lime",
            "Dott", "Tier", "Voi", "Santander Cycles", "Vélib'", "Bicing",
        ],
    },
    "transport_vehicle_insurance_tax": {
        "IT": [
            "Prima Assicurazioni", "UnipolSai Assicurazioni", "Allianz Direct",
            "Genertel", "Linear Assicurazioni", "Conte.it", "Verti Assicurazioni",
            "Quixa", "Zurich Connect", "AXA Assicurazioni", "Generali Italia",
            "Sara Assicurazioni", "Vittoria Assicurazioni", "Reale Mutua",
            "Cattolica Assicurazioni", "Groupama Assicurazioni", "HDI Assicurazioni",
            "Bollo Auto ACI", "Tassa Automobilistica Regionale",
            "ACI Automobile Club d'Italia", "Revisione Auto Dekra",
            "Revisione Ministeriale MCTC", "Norauto", "Carglass", "Doctor Glass",
            "Midas Italia", "Euromaster", "First Stop", "Pneusmarket",
            "Eurorepar Car Service", "Bosch Car Service", "Gommadiretto",
            "Officina Meccanica Auto", "Carrozzeria Riparazioni",
        ],
        "EU": [
            "Admiral Insurance", "Direct Line", "Hastings Direct", "Churchill",
            "Aviva Car Insurance", "LV= Car Insurance", "RAC Breakdown", "AA Breakdown",
            "HUK-COBURG", "Allianz Autoversicherung", "DEVK", "ADAC",
            "Mutua Madrileña", "Línea Directa", "Mapfre Autos", "AXA France Auto",
            "Macif", "MAIF", "GMF", "Matmut", "Halfords Autocentre", "Kwik Fit",
            "ATU Auto-Teile-Unger", "Feu Vert", "Point S", "Midas", "Carglass",
            "TÜV Rheinland", "TÜV Süd", "Dekra", "DVLA Vehicle Tax", "KFZ-Steuer",
            "OeAMTC", "Ad Tyres", "HDI Versicherung",
        ],
    },
    "shopping_clothing_shoes": {
        "IT": [
            "Zara", "H&M", "Bershka", "Pull&Bear", "Stradivarius", "Massimo Dutti",
            "Oysho", "OVS", "Terranova", "Calliope", "Piazza Italia", "Alcott",
            "Gutteridge", "Dan John", "Doppelgänger", "Boggi Milano",
            "Calzedonia", "Intimissimi", "Tezenis", "Falconeri", "Goldenpoint",
            "Yamamay", "Carpisa", "Piquadro", "Benetton", "Sisley",
            "Motivi", "Oltre", "Fiorella Rubino", "Elena Mirò", "Conbipel",
            "Scarpe&Scarpe", "Pittarosso", "Bata", "Geox", "Primadonna Collection",
            "Foot Locker", "AW LAB", "JD Sports", "Snipes", "Nike Store",
            "Adidas Store", "Puma Store", "Levi's", "Guess", "Diesel",
            "Max Mara", "Pinko", "Liu Jo", "Twinset", "Patrizia Pepe",
            "Zalando", "ASOS", "Vinted Shopping", "Yoox", "Luisaviaroma",
        ],
        "EU": [
            "Primark", "Mango", "Uniqlo", "COS", "& Other Stories", "Arket",
            "Weekday", "Monki", "Next", "Marks & Spencer", "River Island",
            "New Look", "Topshop", "TK Maxx", "C&A", "KiK", "Peek & Cloppenburg",
            "S.Oliver", "Tom Tailor", "Esprit", "Marc O'Polo", "Jack & Jones",
            "Vero Moda", "Only", "Kiabi", "Celio", "Jules", "Etam", "Promod",
            "Sandro", "Maje", "Courir", "Size?", "Schuh", "Deichmann",
            "Sarenza", "About You", "Boozt", "Cortefiel", "Springfield",
            "Sfera", "El Ganso", "Scalpers", "Bimba y Lola",
        ],
    },
    "shopping_electronics": {
        "IT": [
            "MediaWorld", "Unieuro", "Euronics", "Expert", "Trony", "Comet",
            "Apple Store", "R-Store Apple Premium", "Juice Apple", "C&C Apple",
            "Samsung Experience Store", "Xiaomi Store", "Dyson Demo Store",
            "Eprice", "Monclick", "BPM Power", "Refurbed", "Back Market",
            "Swappie", "TrenDevice", "Subito Elettronica", "B&O Bang & Olufsen",
            "Bose Store", "Foto Ema", "Ollo Store", "PC Frog",
            "Riparazione Smartphone iRiparo", "Clinica iPhone",
        ],
        "EU": [
            "MediaMarkt", "Saturn", "Currys", "Argos Tech", "John Lewis Tech",
            "AO.com", "Richer Sounds", "Fnac", "Darty", "Boulanger", "LDLC",
            "Materiel.net", "Coolblue", "Bol.com Electronics", "Alternate",
            "Cyberport", "Notebooksbilliger", "Conrad Electronic", "PCComponentes",
            "Elkjop", "Power", "Gigantti", "Digitec Galaxus", "Interdiscount",
            "Fust", "X-kom", "Komputronik", "Alza", "Worten",
        ],
    },
    "shopping_home_furniture": {
        "IT": [
            "IKEA", "Mondo Convenienza", "Maisons du Monde", "Kasanova",
            "JYSK", "Conforama Italia", "Mercatone Uno", "Chateau d'Ax",
            "Poltronesofà", "Divani & Divani by Natuzzi", "Natuzzi Italia",
            "Scavolini", "Lube Cucine", "Febal Casa", "Kartell", "Flos",
            "Artemide", "Poltrona Frau", "Cassina", "B&B Italia",
            "Zara Home", "H&M Home", "Caleffi", "Bassetti", "Frette",
            "Coin Casa", "Coincasa", "Bialetti Store", "Thun Casa",
            "Westwing", "Sklum", "Dalani", "Maison Zara", "Croff",
        ],
        "EU": [
            "IKEA", "Maisons du Monde", "JYSK", "XXXLutz", "Poco",
            "Mömax", "Roller", "Höffner", "Segmüller", "Porta Möbel",
            "But", "Conforama", "La Redoute Intérieurs", "Habitat", "Alinéa",
            "Dunelm", "DFS", "Sofology", "Made.com", "Loaf", "Wayfair",
            "Sostrene Grene", "Søstrene Grene", "Flying Tiger Copenhagen",
            "Action Home", "Casa", "Kwantum", "Leen Bakker", "Hema Home",
            "BoConcept", "Ligne Roset", "Roche Bobois", "Bolton", "Kave Home",
        ],
    },
    "shopping_general_marketplace": {
        "IT": [
            "Amazon", "Amazon.it", "Amazon Marketplace", "Amazon EU",
            "AliExpress", "Temu", "Shein", "eBay", "Rinascente",
            "Coin", "Upim", "Etsy", "Privalia", "Veepee", "Zalando Privé",
            "Showroomprive", "ManoMano", "Wish", "Banggood",
            "Gruppo Coin", "Excelsior Milano", "Mercatino dell'Usato",
            "Libraccio Marketplace", "IBS Shopping",
        ],
        "EU": [
            "Amazon UK", "Amazon DE", "Amazon FR", "Amazon ES", "Amazon NL",
            "El Corte Inglés", "Galeries Lafayette", "Printemps", "Le Bon Marché",
            "BHV Marais", "KaDeWe", "Galeria Karstadt Kaufhof", "Harrods",
            "Selfridges", "Liberty London", "John Lewis", "Argos", "Very",
            "Bol.com", "Otto.de", "Cdiscount", "Fnac Marketplace", "Rakuten",
            "Allegro", "Empik Marketplace", "Manor", "Digitas Galaxus",
            "Kaufland.de", "Hema", "Action", "Tedi", "Woolworth", "willhaben",
        ],
    },
    "health_pharmacy": {
        "IT": [
            "Farmacia Comunale", "Farmacia San Carlo", "Farmacia Centrale",
            "Farmacia Lloyds", "Benu Farmacia", "Dr. Max Farmacia",
            "Boots Farmacia", "Hippocrates Holding Farmacia", "Lafarmacia.",
            "Redcare", "eFarma", "Farmasave", "Semprefarmacia", "1000Farmacie",
            "Farmaè", "Amicafarmacia", "TopFarmacia", "Farmacia Loreto Gallo",
            "Parafarmacia Conad", "Parafarmacia Esselunga", "Parafarmacia Coop",
            "Sanitaria Ortopedia", "Erboristeria L'Erbolario",
        ],
        "EU": [
            "Boots", "Superdrug Pharmacy", "LloydsPharmacy", "Well Pharmacy",
            "DocMorris", "Shop Apotheke", "Apotea", "Apoteket", "Kronans Apotek",
            "Yliopiston Apteekki", "BENU Pharmacy", "Dr. Max", "Pharma Nord",
            "Atida", "Newpharma", "Farmaline", "Promofarma", "DosFarma",
            "Pharmacie Lafayette", "Citypharma", "Apotheke am Bahnhof",
            "Sanicare", "Medpex", "Holland & Barrett",
        ],
    },
    "health_medical_visits": {
        "IT": [
            "Synlab Italia", "Humanitas", "Centro Medico Santagostino",
            "Gruppo San Donato", "Ospedale San Raffaele", "Istituto Auxologico Italiano",
            "IEO Istituto Europeo di Oncologia", "CDI Centro Diagnostico Italiano",
            "Bianalisi", "Cerba HealthCare Italia", "Lifebrain",
            "Poliambulatorio Medico", "Laboratorio Analisi Cliniche",
            "Centro Fisioterapia e Riabilitazione", "Studio Medico Specialistico",
            "Visita Cardiologica", "Visita Dermatologica", "Studio Psicologia",
            "MioDottore Prenotazioni", "Cup Solidale", "ASL Ticket Visita",
            "Policlinico Gemelli", "Villa Stuart", "UPMC Salvator Mundi",
        ],
        "EU": [
            "Bupa", "Nuffield Health", "Spire Healthcare", "Circle Health Group",
            "HCA Healthcare UK", "Ramsay Santé", "Elsan", "Doctolib",
            "Quirónsalud", "Sanitas", "HM Hospitales", "Vithas",
            "Helios Kliniken", "Asklepios Kliniken", "Sana Kliniken",
            "Medicover", "Lux Med", "Synlab", "Unilabs", "Affidea",
            "Cerba Healthcare", "Kry / Livi", "Babylon Health", "Ada Health",
        ],
    },
    "health_dentist_optics": {
        "IT": [
            "DentalPro", "Centro Odontoiatrico Primo", "Bludental", "Vitaldent",
            "Clinica Dentale", "Studio Dentistico Associato", "Odontosalute",
            "Dentista Ortodonzia", "Implantologia Dentale",
            "Salmoiraghi & Viganò", "GrandVision Italy", "Nau!", "Lama Optical",
            "VisionOttica", "Ottica Avanzi", "Sunglass Hut", "Ray-Ban Store",
            "Ottica ItalianOptic", "Centro Ottico Fielmann", "Amevista",
            "1000Lenti", "Lentiamo", "Lenti a Contatto Express",
            "Studio Oculistico", "Clinica Oculistica Vista",
        ],
        "EU": [
            "Specsavers", "Vision Express", "Fielmann", "Apollo-Optik",
            "Mister Spex", "Alain Afflelou", "Krys", "Optic 2000", "Générale d'Optique",
            "GrandOptical", "Hans Anders", "Pearle Opticiens", "Multiopticas",
            "General Optica", "Óptica2000", "Ace & Tate", "Jimmy Fairly",
            "MyDentist", "Bupa Dental Care", "Vitaldent", "Sanitas Dental",
            "Colosseum Dental", "Dentix", "Lenstore", "VisionDirect",
        ],
    },
    "health_personal_grooming": {
        "IT": [
            "Sephora", "Douglas", "Limoni", "La Gardenia", "Marionnaud",
            "Pinalli", "Ethos Profumerie", "Naïma Profumerie",
            "KIKO Milano", "PUPA Milano", "Wycon Cosmetics", "Astra Make-Up",
            "MAC Cosmetics", "Lush", "The Body Shop", "L'Occitane en Provence",
            "Yves Rocher", "Rituals", "Acqua & Sapone", "Tigotà", "Caddy's",
            "dm drogerie markt Italia", "Risparmio Casa Cura Persona",
            "Jean Louis David", "Toni & Guy", "Aldo Coppola", "Compagnia della Bellezza",
            "Franck Provost", "Parrucchiere Unisex", "Barber Shop", "Centro Estetico",
            "Nail Bar Manicure", "Depilazione Laser Centros", "Nomasvello",
        ],
        "EU": [
            "Sephora", "Douglas", "dm-drogerie markt", "Rossmann", "Müller",
            "Superdrug", "Space NK", "Cult Beauty", "Feelunique",
            "Lookfantastic", "Notino", "Nocibé", "Marionnaud", "Yves Rocher",
            "KIKO Milano", "Rituals", "Lush", "Bipa", "Normal", "Kruidvat",
            "Etos", "Druni", "Primor", "Arenal", "Jean Louis David",
            "Jacques Dessange", "Toni & Guy", "Rush Hair", "Treatwell",
        ],
    },
    "leisure_streaming_subscriptions": {
        "IT": [
            "Netflix", "Spotify", "Spotify AB", "Disney+", "Amazon Prime Video",
            "Prime Video Channels", "YouTube Premium", "YouTube Music",
            "Apple One", "Apple TV+", "Apple Music", "Apple Services",
            "DAZN", "Now TV", "Sky Go", "Sky Stream", "Discovery+",
            "Paramount+", "Mediaset Infinity+", "RaiPlay Sound", "MUBI",
            "Crunchyroll", "Twitch Subscription", "Deezer", "Tidal", "Qobuz",
            "SoundCloud Go+", "Audible", "Storytel", "Rakuten TV",
            "Google One", "iCloud+ Storage", "TIMVISION",
        ],
        "EU": [
            "Netflix", "Spotify", "Disney+", "Amazon Prime", "Apple TV+",
            "YouTube Premium", "DAZN", "Canal+", "Molotov TV", "OCS",
            "Joyn", "RTL+", "MagentaTV", "WOW TV", "Sky UK", "NOW UK",
            "ITVX Premium", "BritBox", "Channel 4+", "Viaplay", "Videoland",
            "NLZIET", "Movistar Plus+", "Filmin", "Atresplayer", "Mitele Plus",
            "Streamz", "Blue TV", "Player.pl", "Voyo", "Audible", "Storytel",
        ],
    },
    "leisure_cinema_theatre_events": {
        "IT": [
            "The Space Cinema", "UCI Cinemas", "Notorious Cinemas",
            "Anteo Palazzo del Cinema", "Circuito Cinema", "Arcadia Cinema",
            "Multisala Oz", "Cinema Barberini", "Cinema Adriano",
            "TicketOne", "Vivaticket", "Ticketmaster Italia", "Dice.fm",
            "Mailticket", "Fever Italia", "Xceed", "Boxol", "TicketSms",
            "Teatro alla Scala", "Teatro dell'Opera di Roma", "Teatro San Carlo",
            "Arena di Verona", "Teatro Regio Torino", "Piccolo Teatro Milano",
            "Auditorium Parco della Musica", "Teatro Sistina", "Teatro Brancaccio",
            "Teatro degli Arcimboldi", "Teatro Manzoni", "Blue Note Milano",
            "San Siro Stadio Biglietteria", "Autodromo Nazionale Monza",
        ],
        "EU": [
            "Odeon Cinemas", "Vue Cinemas", "Cineworld", "Picturehouse",
            "Curzon Cinemas", "Everyman Cinema", "Pathé", "Gaumont",
            "UGC Ciné Cité", "MK2", "CGR Cinémas", "Kinepolis",
            "CinemaxX", "Kinopolis", "UCI Kinowelt", "Cinesa", "Yelmo Cines",
            "Kinépolis España", "Vue NL", "Pathé NL", "Ticketmaster",
            "Eventim", "CTS Eventim", "See Tickets", "AXS", "StubHub",
            "Fnac Spectacles", "Entradas.com", "Billets.fr", "Royal Opera House",
        ],
    },
    "leisure_books_culture": {
        "IT": [
            "La Feltrinelli", "Mondadori Store", "Libraccio", "IBS.it",
            "Hoepli", "Giunti al Punto", "Ubik Librerie", "Librerie Coop",
            "Libreria Rizzoli", "Libreria Laterza", "Edicola Centrale",
            "Corriere della Sera", "La Repubblica", "Il Sole 24 Ore",
            "Il Post", "Internazionale", "La Stampa", "Il Fatto Quotidiano",
            "Gazzetta dello Sport", "Kindle Store", "Kobo Rakuten",
            "Readly", "Panini Comics", "Star Comics", "Sergio Bonelli Editore",
            "Fumetteria Comics", "Mostra d'Arte Palazzo Reale",
            "Biennale di Venezia", "Triennale Milano",
        ],
        "EU": [
            "Waterstones", "WHSmith", "Foyles", "Blackwell's", "Daunt Books",
            "Thalia", "Hugendubel", "Osiander", "Mayersche", "Dussmann",
            "Fnac Livres", "Cultura", "Gibert Joseph", "Furet du Nord",
            "Casa del Libro", "Abacus Cooperativa", "Elkar",
            "Standaard Boekhandel", "Bruna", "AKO", "De Slegte",
            "Orell Füssli", "Akademibokhandeln", "Adlibris", "Empik",
            "Bertrand Livreiros", "The Economist", "Financial Times",
            "The Guardian", "Le Monde", "Der Spiegel", "El País",
        ],
    },
    "leisure_gaming": {
        "IT": [
            "PlayStation Store", "Sony Interactive Entertainment",
            "Xbox Game Pass", "Microsoft Xbox Store", "Nintendo eShop",
            "Steam", "Valve Corporation", "Epic Games Store", "Riot Games",
            "Blizzard Entertainment", "EA Electronic Arts", "Ubisoft Connect",
            "Rockstar Games", "Roblox", "Minecraft Marketplace", "Twitch Bits",
            "Instant Gaming", "Eneba", "CDKeys", "Kinguin", "Humble Bundle",
            "GOG.com", "GameStop Italia", "Gamelife", "Supercell", "HoYoverse",
            "Square Enix", "Bandai Namco", "Capcom", "Sala Giochi Arcade",
        ],
        "EU": [
            "PlayStation Network", "Xbox Live", "Nintendo Europe", "Steam Games",
            "Game UK", "CeX Entertainment", "Micromania-Zing", "Elbenwald",
            "Coolshop", "Nedgame", "Game Mania", "XtraLife", "Instant Gaming",
            "G2A", "Faceit", "Board Game Arena", "Games Workshop", "Warhammer",
        ],
    },
    "sport_gym_memberships": {
        "IT": [
            "Virgin Active", "McFIT", "FitActive", "Anytime Fitness",
            "Orange Palestre", "GetFit", "20Hours", "Downtown Palestre",
            "Prime Palestre", "WebFit", "Tonic Fitness", "Heaven Sporting Club",
            "Virgin Active Collection", "CrossFit Box", "Centro Sportivo Comunale",
            "Piscina Comunale", "Piscina Acquatica", "Club Tennis Padel",
            "Padel Club Milano", "Circolo Sportivo", "Scuola Nuoto",
            "Studio Pilates Reformer", "Centro Yoga Shala", "Scuola Arti Marziali",
            "Arrampicata Indoor Boulder", "Urban Fitness", "FitExpress",
        ],
        "EU": [
            "PureGym", "The Gym Group", "David Lloyd Clubs", "Nuffield Health Gym",
            "Third Space", "Virgin Active", "Basic-Fit", "McFIT", "FitX",
            "John Reed Fitness", "Gold's Gym Germany", "Holmes Place",
            "Fitness Park", "Neoness", "L'Orange Bleue", "Keepcool",
            "Metropolitan Sport Club", "VivaGym", "Altafit", "GO fit",
            "TrainMore", "SportCity", "SATS", "Fitness24Seven", "ClassPass",
        ],
    },
    "sport_equipment_wear": {
        "IT": [
            "Decathlon", "Cisalfa Sport", "Sportler", "DF Sport Specialist",
            "Maxi Sport", "Longoni Sport", "Nencini Sport", "Rossini Sport",
            "Gialdini", "Tutto Sport", "Bottero Ski", "Catti Sport",
            "Koala Sport", "Verde Pisello Milano", "Running Warehouse Europe",
            "Deporvillage", "PrivateSportShop", "Alltricks", "Bike24",
            "Cicli Lombardo", "Bianchi Store", "Specialized Store",
            "Trek Bicycle", "The North Face Store", "Patagonia Store",
            "Salomon Store", "Salewa Mountain Shop", "Arc'teryx",
        ],
        "EU": [
            "Decathlon", "Intersport", "Sports Direct",
            "Footasylum", "Sweaty Betty", "Lululemon", "Gymshark",
            "Go Outdoors", "Cotswold Outdoor", "Evans Cycles", "Halfords Cycling",
            "Wiggle", "Chain Reaction Cycles", "SportScheck", "Engelhorn Sports",
            "Globetrotter", "Bergzeit", "Bike-Components", "Rose Bikes",
            "Canyon Bicycles", "Au Vieux Campeur", "Alltricks",
            "Sprinter", "Forum Sport", "Tradeinn", "Deporvillage",
            "Bever", "Perry Sport", "XXL Sport", "Stadium", "Ochsner Sport",
        ],
    },
    "sport_wellness_spa": {
        "IT": [
            "QC Terme", "QC Terme Milano", "QC Terme Torino", "QC Terme Roma",
            "QC Terme Dolomiti", "QC Terme Bormio", "Terme di Saturnia",
            "Terme di Sirmione", "Aquaria Thermal SPA", "Terme di Merano",
            "Terme Preistoriche Montegrotto", "Abano Terme Spa",
            "Aquardens Terme Verona", "Asmana Wellness World", "Monticello SPA",
            "Grotta Giusti Thermal Spa", "Lefay Resort & SPA", "Fonteverde Spa",
            "Terme di Chianciano", "Terme di Montecatini", "Terme di Boario",
            "Terme di San Pellegrino", "Terme di Pré-Saint-Didier",
            "Bagni di Bormio", "Terme di Riccione", "Centro Benessere Hammam",
            "Centro Massaggi Orientali", "Centro Massaggi Thai",
        ],
        "EU": [
            "Therme Erding", "Vabali Spa Berlin", "Vabali Spa Düsseldorf",
            "Liquidrom Berlin", "Therme Wien", "Aqua Dome Tirol",
            "Caracalla Therme Baden-Baden", "Friedrichsbad", "Thermae 2000",
            "Thermes de Spa", "Caldea Andorra", "Bains de Lavey",
            "Tamina Therme", "Bath Thermae Spa", "Champneys", "Center Parcs Aqua Mundo",
            "Széchenyi Thermal Bath", "Gellért Thermal Bath", "Blue Lagoon Iceland",
            "Spa Diane Barrière", "Les Bains du Marais", "AIREE Ancient Baths",
        ],
    },
    "travel_flights": {
        "IT": [
            "Ryanair", "EasyJet", "Wizz Air", "ITA Airways", "Neos Air",
            "Air Dolomiti", "Volotea", "Vueling", "SkyAlps", "Aeroitalia",
            "Lufthansa", "Air France", "KLM", "British Airways", "Iberia",
            "Swiss International Air Lines", "Austrian Airlines", "Brussels Airlines",
            "TAP Air Portugal", "Aegean Airlines", "Turkish Airlines",
            "Emirates", "Qatar Airways", "Etihad Airways", "Delta Air Lines",
            "United Airlines", "American Airlines", "eDreams", "Volagratis",
            "Lastminute.com", "Skyscanner", "Kiwi.com", "Opodo", "GoToGate", "Trip.com",
        ],
        "EU": [
            "Ryanair", "EasyJet", "Wizz Air", "Lufthansa", "Eurowings",
            "Condor", "Air France", "Transavia", "KLM", "British Airways",
            "Jet2", "TUI fly", "Virgin Atlantic", "Aer Lingus", "Iberia",
            "Iberia Express", "Vueling", "Air Europa", "TAP Air Portugal",
            "Swiss", "Austrian Airlines", "Brussels Airlines", "Luxair",
            "SAS Scandinavian Airlines", "Norwegian Air Shuttle", "Finnair",
            "LOT Polish Airlines", "airBaltic", "Icelandair", "Smartwings",
            "TAROM", "Croatia Airlines", "Sky Express", "Pegasus Airlines",
            "Trip.com",
        ],
    },
    "travel_lodging": {
        "IT": [
            "Booking.com", "Airbnb", "Expedia", "Hotels.com", "Trivago",
            "Hostelworld", "Vrbo", "Agoda", "eBooking", "HotelTonight",
            "B&B Hotels Italia", "Starhotels", "UNAHOTELS", "NH Hotels Italia",
            "NH Collection", "Best Western Italia", "Marriott Bonvoy",
            "Hilton Hotels", "Accor Hotels", "Ibis", "Novotel", "Mercure",
            "Ostello Bello", "Club Esse", "Bluserena", "Alpitour", "Veratour",
            "Valtur", "TH Resorts", "Falkensteiner", "Agriturismo Italia",
            "Bed and Breakfast Italia", "Casa Vacanze Turistica", "Campeggio Village",
        ],
        "EU": [
            "Booking.com", "Airbnb", "Expedia", "Premier Inn", "Travelodge",
            "easyHotel", "Motel One", "Meininger Hotels", "A&O Hostels",
            "Generator Hostels", "St Christopher's Inns", "CitizenM",
            "Accor ALL", "Ibis Budget", "Ibis Styles", "Novotel", "Mercure",
            "Sofitel", "Pullman", "Campanile", "Kyriad", "Première Classe",
            "B&B Hotels", "Meliá Hotels", "Barceló Hotels", "RIU Hotels",
            "Iberostar", "Paradores", "Scandic Hotels", "Nordic Choice Strawberry",
            "Pierre & Vacances", "Center Parcs", "Eurocamp", "Club Med",
        ],
    },
    "travel_car_rental": {
        "IT": [
            "Sixt", "Europcar", "Hertz", "Avis", "Budget", "Enterprise",
            "Alamo", "National Car Rental", "Thrifty", "Dollar",
            "Sicily by Car", "Locauto Rent", "Maggiore", "Leasys Rent",
            "Drivalia", "Noleggiare", "Goldcar", "Centauro Rent a Car",
            "Autovia", "B-Rent", "Ecovia", "Target Rent", "Rentalcars.com",
            "DiscoverCars", "AutoEurope", "Rentalia Camper", "Yescapa Camper",
        ],
        "EU": [
            "Sixt", "Europcar", "Hertz", "Avis", "Budget", "Enterprise",
            "Alamo", "Goldcar", "Centauro", "Record go", "Ok Mobility",
            "ClickRent", "Cicar", "Firefly", "Green Motion", "Keddy by Europcar",
            "Buchbinder", "Starcar", "Ada Location", "Virtuo", "Getaround",
            "SnappCar", "Turo", "Indie Campers", "McRent", "Roadsurfer",
        ],
    },
    "travel_attractions_tours": {
        "IT": [
            "GetYourGuide", "Tiqets", "Viator", "Civitatis", "Musement", "Klook",
            "Gardaland", "Mirabilandia", "Leolandia", "Zoomarine",
            "Cinecittà World", "MagicLand", "Acquario di Genova", "CanevaWorld",
            "Movieland", "Italia in Miniatura", "Oltremare Riccione",
            "Bioparco di Roma", "Zoom Torino", "Musei Vaticani",
            "Galleria degli Uffizi", "Parco Archeologico del Colosseo",
            "Museo Egizio Torino", "Parco Archeologico di Pompei",
            "Reggia di Caserta", "Pinacoteca di Brera", "Palazzo Ducale Venezia",
            "Museo Nazionale Scienza e Tecnologia", "Villa Borghese",
            "Funivia Monte Bianco Skyway", "Navigazione Laghi",
        ],
        "EU": [
            "Disneyland Paris", "Parc Astérix", "Puy du Fou", "Futuroscope",
            "Europa-Park", "Phantasialand", "Heide Park", "Movie Park Germany",
            "PortAventura World", "Parque Warner Madrid", "Siam Park",
            "Efteling", "Tivoli Gardens", "Legoland Billund", "Legoland Windsor",
            "Alton Towers", "Thorpe Park", "Chessington World of Adventures",
            "Liseberg", "Gröna Lund", "Prater Wien", "Energylandia",
            "Musée du Louvre", "Tour Eiffel", "Château de Versailles",
            "Sagrada Família", "Museo del Prado", "Alhambra Granada",
            "Rijksmuseum", "Van Gogh Museum", "Anne Frank House",
            "London Eye", "Tower of London", "Madame Tussauds",
        ],
    },
    "family_education_school": {
        "IT": [
            "Retta Asilo Nido", "Mensa Scolastica Comunale", "Trasporto Scolastico",
            "PagoPA Tasse Scolastiche", "Contributo Scolastico Istituto",
            "Tassa Universitaria", "Politecnico di Milano", "Università di Bologna",
            "Sapienza Università di Roma", "Università Bocconi",
            "Università Cattolica del Sacro Cuore", "Luiss Guido Carli",
            "Università di Padova", "Università di Torino", "Università di Firenze",
            "Università Federico II Napoli", "Università Ca' Foscari Venezia",
            "Scuola Materna Paritaria", "Doposcuola Educativo", "Centro Estivo Ragazzi",
            "Campo Estivo Bambini", "Libreria Scolastica Libri di Testo",
            "Ripetizioni Scolastiche", "Babysitter Sitly", "British Institutes",
            "Autoscuola Scuola Guida",
        ],
        "EU": [
            "Kita Gebühren", "Kinderbetreuung", "Schülerhilfe", "Studienkreis",
            "Studentenwerk", "ParentPay", "Squid Card School", "Wisepay",
            "Kumon", "Explore Learning", "Kip McGrath", "École Maternelle",
            "Cantine Scolaire", "Périscolaire", "Babilou Crèche",
            "Les Petits Chaperons Rouges", "Bright Horizons", "Busy Bees Nurseries",
            "Goethe-Institut", "Alliance Française", "Instituto Cervantes",
            "British Council", "Lycée Français", "DUO Studiefinanciering",
        ],
    },
    "family_baby_toys": {
        "IT": [
            "Prénatal", "Chicco", "Toys Center", "Bimbostore", "Città del Sole",
            "Rocco Giocattoli", "Lego Store", "Giochi Preziosi",
            "Original Marines", "Idexé", "Brums", "Kiabi Kids", "Petit Bateau",
            "Okaïdi", "Mayoral", "Chicco Shop", "Peg Perego", "Inglesina",
            "Cybex", "Stokke", "Bugaboo", "Pampers Online Shop",
            "Fauna Giocattoli", "Mondo Giocattoli", "Il Mondo dei Bambini",
        ],
        "EU": [
            "Smyths Toys", "The Entertainer", "Hamleys", "Build-A-Bear Workshop",
            "Lego Store", "King Jouet", "JouéClub", "La Grande Récré", "Oxybul",
            "Vertbaudet", "Orchestra", "Du Pareil au Même", "Jacadi", "Sergent Major",
            "Mothercare", "Mamas & Papas", "JoJo Maman Bébé",
            "BabyOne", "Babymarkt.de", "myToys", "Smyth Toys Superstores",
            "Juguettos", "Toy Planet", "Intertoys", "Top1Toys", "Prenatal NL",
            "Smyk", "BR-Leker", "Lekia",
        ],
    },
    "family_pets_care": {
        "IT": [
            "Arcaplanet", "L'Isola dei Tesori", "Maxi Zoo Italia", "Zooplus",
            "Bauzaar", "Bitiba", "Miscota", "Roba da Cani", "Fortesan",
            "Petmark", "Viridea Pet", "Agrizoo", "Clinica Veterinaria",
            "Ambulatorio Veterinario", "Ospedale Veterinario", "Pronto Soccorso Veterinario",
            "Toelettatura Cani e Gatti", "Pensione per Cani Asilo Cinofilo",
            "Educatore Cinofilo", "Assicurazione Animali Domestici",
        ],
        "EU": [
            "Pets at Home", "Jollyes", "Vets4Pets", "Medivet", "CVS Vets",
            "Fressnapf", "Futterhaus", "Das Futterhaus", "Zooplus", "ZooRoyal",
            "Zooroyal", "Maxi Zoo", "Jardiland", "Animalis", "Truffaut",
            "Maxizoo France", "Tom&Co", "Aveve", "Kiwoko", "Tiendanimal",
            "Pets Place", "Welkoop", "AniCura", "Evidensia", "Musti ja Mirri",
            "Arken Zoo", "Qualipet",
        ],
    },
    "financial_bank_fees": {
        "IT": [
            "Intesa Sanpaolo Canone", "UniCredit My Genius", "Fineco Bank",
            "Banco BPM", "BPER Banca", "Monte dei Paschi di Siena", "Credem",
            "Banca Mediolanum", "Banca Sella", "Hype", "N26", "Revolut",
            "Wise", "Bunq", "BBVA Italia", "ING Conto Corrente Arancio",
            "Illimity Bank", "Buddybank", "Isybank", "Mediobanca Premier",
            "Widiba", "Webank", "Banca Popolare di Sondrio", "Crédit Agricole Italia",
            "BNL BNP Paribas", "Deutsche Bank Italia", "PostePay Evolution Canone",
            "BancoPosta Canone", "Nexi Payments", "American Express Quota",
            "PayPal Commissioni", "Satispay Business Fee", "SumUp Fee",
            "Imposta di Bollo Conto Corrente", "Commissione Bonifico SEPA",
            "Commissione Prelievo ATM", "Euronet ATM Fee",
            "Canone piano Premium", "Revolut Bank UAB",
        ],
        "EU": [
            "Revolut", "N26", "Wise", "Bunq", "Monzo", "Starling Bank",
            "Chase UK", "Tide", "Curve", "Lydia", "Sumeria", "BoursoBank",
            "Fortuneo", "Hello bank!", "Qonto", "Vivid Money", "Trade Republic",
            "Scalable Capital", "Barclays", "HSBC", "Lloyds Bank", "NatWest",
            "Santander", "CaixaBank", "Sabadell", "Bankinter", "BNP Paribas",
            "Société Générale", "Crédit Agricole", "LCL", "Deutsche Bank",
            "Commerzbank", "Sparkasse", "Volksbank", "DKB", "ING", "ABN AMRO",
            "Rabobank", "KBC", "UBS", "PostFinance", "Raiffeisen",
        ],
    },
    "financial_loans_installments": {
        "IT": [
            "Klarna", "Scalapay", "PayPal Paga in 3 Rate", "PagoDIL",
            "Cofidis", "Findomestic Banca", "Agos Ducato", "Compass Banca",
            "Prestitalia", "Younited Credit", "Santander Consumer Bank",
            "Pitagora Finanziamenti", "Sella Personal Credit", "Creditis",
            "BNL Finance", "Rata Prestito Personale", "Cessione del Quinto",
            "CA Auto Bank", "FCA Bank Finanziamento", "Volkswagen Financial Services",
            "BMW Bank Italia", "Mercedes-Benz Financial", "Stellantis Financial",
            "Renault Mobilize Financial", "Toyota Financial Services",
            "Rata Carta Revolving", "Rata Finanziamento Elettronica",
        ],
        "EU": [
            "Klarna", "Clearpay", "Afterpay", "Alma Pay", "Oney", "Cetelem",
            "Cofidis", "Floa Bank", "Younited Credit", "Billie", "Riverty",
            "Zopa", "Monzo Flex", "Tymit", "Auxmoney", "Smava", "Targobank Kredit",
            "Creditplus", "Ikano Bank", "Santander Consumer", "WiZink",
            "Pepper Money", "Novuna", "Creation Finance", "Barclays Partner Finance",
            "Lendable", "Ratesetter", "Resurs Bank",
        ],
    },
    "financial_insurance_pension": {
        "IT": [
            "Fondo Cometa", "Fondo Fonte", "Fondo Est", "Fondo Priamo",
            "Fondo Byblos", "Fondo Previmoda", "Fondo Cooperlavoro", "Solidarietà Veneto",
            "Laborfonds", "Alleanza Assicurazioni", "Generali Italia Vita",
            "UnipolSai Previdenza", "Poste Vita", "Allianz Previdenza",
            "Intesa Sanpaolo Vita", "Vittoria Assicurazioni Vita", "AXA MPS Vita",
            "Zurich Investments Life", "Reale Mutua Vita", "Mediolanum Vita",
            "Moneyfarm Previdenza", "Propensione.it", "SecondaPensione Amundi",
            "Allianz Insieme", "Polizza Vita Caso Morte", "Polizza Infortuni",
            "Polizza Casa e Famiglia", "Heymondo Assicurazione Viaggio",
            "Columbus Assicurazioni", "Europ Assistance", "Allianz Global Assistance",
            "AXA Partners Travel", "Coverwise",
        ],
        "EU": [
            "Aviva", "Legal & General", "Scottish Widows", "Standard Life",
            "Prudential", "Royal London", "Vitality Life", "Aegon", "NN Group",
            "ASR Verzekeringen", "Achmea", "Allianz Leben", "Ergo Versicherung",
            "R+V Versicherung", "Gothaer", "Debeka", "Signal Iduna",
            "AXA France", "CNP Assurances", "Groupama", "AG2R La Mondiale",
            "Malakoff Humanis", "Mapfre Vida", "VidaCaixa", "Mutua Madrileña Vida",
            "Swiss Life", "Baloise", "Helvetia", "Zurich Insurance",
            "PensionBee", "Vanguard Pension", "Fidelity SIPP", "Hargreaves Lansdown",
        ],
    },
    "taxes_income_property": {
        "IT": [
            "Agenzia delle Entrate", "Modello F24", "F24 Semplificato",
            "F24 Ordinario", "F24 Elide", "IMU Imposta Municipale Unica",
            "IRPEF Acconto e Saldo", "IRES Imposta Società", "IRAP Regionale",
            "Cedolare Secca Affitti", "Imposta di Registro", "Addizionale Regionale IRPEF",
            "Addizionale Comunale IRPEF", "Agenzia delle Entrate Riscossione",
            "Cartella Esattoriale AdER", "Rottamazione Quater",
            "INPS Contributi", "INPS Gestione Separata", "INPS Artigiani e Commercianti",
            "INAIL Premi Assicurativi", "Cassa Forense", "ENPAM", "Inarcassa",
            "CIPAG Geometri", "CNPADC Commercialisti",
        ],
        "EU": [
            "HMRC Self Assessment", "HMRC PAYE", "HM Revenue & Customs",
            "Council Tax", "Stamp Duty Land Tax", "Finanzamt", "ELSTER Steuer",
            "Einkommensteuer", "Grundsteuer", "Gewerbesteuer",
            "DGFiP Impôts.gouv.fr", "Trésor Public Impôts", "Taxe Foncière",
            "Agencia Tributaria AEAT", "Hacienda IRPF", "IBI Impuesto Bienes Inmuebles",
            "Belastingdienst", "Gemeentelijke Belastingen", "Skatteverket",
            "Skatteetaten", "Verohallinto", "Urząd Skarbowy", "Autoridade Tributária",
            "Revenue Commissioners Ireland", "SPF Finances Belgium",
        ],
    },
    "taxes_fines_penalties": {
        "IT": [
            "Polizia Municipale Multa", "Polizia Locale Verbale",
            "Contravvenzione Codice della Strada", "Verbale ZTL",
            "Autovelox Sanzione", "Tutor Autostradale Verbale",
            "Polizia Stradale Sanzione", "Prefettura Sanzione Amministrativa",
            "Comune di Milano Multa", "Comune di Roma Verbale",
            "Comune di Torino Sanzione", "Comune di Napoli Multa",
            "Comune di Firenze Verbale", "Comune di Bologna Sanzione",
            "Soris Torino Sanzioni", "PagoPA Verbale CdS",
            "Divieto di Sosta Verbale", "Avviso Bonario Sanzione",
            "Ravvedimento Operoso Sanzione", "Interessi di Mora Tributari",
            "Multa Trasporto Pubblico", "Sanzione Amministrativa Regionale",
        ],
        "EU": [
            "ANTAI Amendes.gouv.fr", "Amende Forfaitaire", "Stationnement FPS",
            "Bußgeldstelle", "Ordnungsamt Bußgeld", "Kraftfahrt-Bundesamt",
            "DGT Multas", "Ayuntamiento Multa Tráfico", "ORA Sanción",
            "CJIB Verkeersboete", "Parkeerboete Gemeente",
            "TfL Penalty Charge Notice", "Dart Charge Penalty",
            "Parking Charge Notice PCN", "DVLA Fine", "City Council Penalty",
            "Police Municipal Fine", "Verwaltungsstrafe Magistrat",
        ],
    },
    "taxes_public_services": {
        "IT": [
            "PagoPA", "Poste Italiane Bollettino", "Poste Italiane Marca da Bollo",
            "Bollettino Postale 896", "Bollettino Postale 674",
            "Ministero dell'Interno Carta d'Identità CIE",
            "Ministero degli Esteri Passaporto", "Questura Diritti Passaporto",
            "Comune Diritti di Segreteria", "Certificato Anagrafe ANPR",
            "Motorizzazione Civile Diritti", "Portale dell'Automobilista",
            "ACI Pratiche Auto", "PRA Pubblico Registro Automobilistico",
            "Camera di Commercio Diritti Camerali", "InfoCamere Registro Imprese",
            "SPID PosteID", "InfoCert Firma Digitale", "Aruba PEC",
            "Namirial Firma Digitale", "Conservatoria Registri Immobiliari",
            "Tribunale Contributo Unificato", "Ticket Sanitario Regionale",
            "Tassa Concessione Governativa", "Marca da Bollo Telematica",
            "CAF ACLI", "CAF CISL", "CAF UIL", "CAF CGIL",
            "Patronato INCA", "Patronato ACLI", "Studio Commercialista",
            "Taxfix Italia", "Fiscozen", "FlexTax",
        ],
        "EU": [
            "Gov.uk Passport Office", "UK Visas and Immigration", "DVLA Fee",
            "Royal Mail Fee", "Post Office Public Services",
            "ANTS France Titres", "Timbre Fiscal France", "La Poste Timbre Fiscal",
            "Bürgeramt Gebühren", "Standesamt Gebühr", "Einwohnermeldeamt",
            "Ayuntamiento Tasas", "Policía Nacional Tasa DNI", "Correos Tasas",
            "DigiD Gemeente", "MijnOverheid", "PostNL Service",
            "bpost Services", "Guichet.lu", "eID Belgium Fee", "Österreichische Post",
            "Taxfix", "WISO Steuer",
        ],
    },
    "work_courses_training": {
        "IT": [
            "Udemy", "Coursera", "MasterClass", "Domestika", "LinkedIn Learning",
            "Pluralsight", "edX", "Udacity", "Skillshare", "Codecademy",
            "DataCamp", "Boolean Careers", "Epicode", "Start2Impact",
            "Aulab", "Develhope", "24ORE Business School", "SDA Bocconi",
            "Luiss Business School", "MIP Polimi Graduate School of Management",
            "Talent Garden Innovation School", "Babbel", "Busuu",
            "Duolingo Super", "Preply", "Cambly", "Brilliant.org",
            "Corsi.it", "Learnn", "Lacerba", "Formazione Professionale ECM",
        ],
        "EU": [
            "Udemy", "Coursera", "OpenClassrooms", "Le Wagon", "Ironhack",
            "FutureLearn", "British Council Learning", "Goethe-Institut Online",
            "Berlitz", "Wall Street English", "EF Education First",
            "IU International University", "FernUniversität in Hagen",
            "Open University", "edX", "DataCamp", "Codecademy", "Babbel",
            "Busuu", "Platzi", "Mimo", "Blinkist", "Headway",
        ],
    },
    "work_software_saas": {
        "IT": [
            "OpenAI ChatGPT", "Anthropic Claude", "Perplexity Pro", "GitHub Copilot",
            "GitHub", "Cursor AI", "Midjourney", "Google Workspace", "Google Cloud",
            "Microsoft 365", "Microsoft Azure", "Adobe Creative Cloud", "Canva Pro",
            "Figma", "Notion", "Slack", "Zoom", "Linear", "Atlassian Jira",
            "Trello", "Asana", "Monday.com", "Miro", "Vercel", "Netlify",
            "Cloudflare", "AWS Amazon Web Services", "DigitalOcean", "Hetzner",
            "OVHcloud", "Aruba Cloud", "Aruba Domini", "Register.it", "Serverplan",
            "SiteGround", "GoDaddy", "Namecheap", "1Password", "Bitwarden",
            "NordVPN", "ExpressVPN", "Proton Mail", "Proton VPN", "Dropbox",
            "Mailchimp", "HubSpot", "Fatture in Cloud", "TeamSystem", "Zucchetti",
            "DeepL Pro", "Grammarly", "Zapier", "Make.com", "JetBrains",
            "Sentry", "Datadog", "Supabase", "Stripe Atlas", "Shopify",
        ],
        "EU": [
            "OpenAI", "Anthropic", "Mistral AI", "DeepL", "Proton AG",
            "Hetzner Online", "OVHcloud", "IONOS", "Strato", "Scaleway",
            "Infomaniak", "JetBrains", "Typeform", "Pipedrive", "Brevo",
            "Holded", "Qonto SaaS", "Factorial HR", "Personio", "Lexoffice",
            "SevDesk", "Datev", "Exact Online", "Pennylane", "Xero", "Sage",
            "FreeAgent", "Canva", "Figma", "Notion", "Slack", "Zoom",
            "Nord Security", "Surfshark", "Mullvad VPN", "Tresorit", "pCloud",
        ],
    },
    "work_office_coworking": {
        "IT": [
            "Talent Garden", "Regus", "Copernico", "Spaces", "WeWork",
            "Impact Hub", "Base Milano", "YoRoom", "WAO Coworking", "Cowo",
            "Multiverso Coworking", "Toolbox Coworking Torino", "Fabbrica del Vapore",
            "Buffetti", "Lyreco Italia", "Mondoffice", "Viking Direct",
            "Rajapack Italia", "Staples", "Cartoleria Ufficio",
            "Mail Boxes Etc.", "DHL Express", "UPS Store", "TNT FedEx Spedizioni",
            "GLS Corriere", "Bartolini BRT", "Poste Delivery Business",
            "InPost Spedizioni", "Packlink", "Sendcloud",
        ],
        "EU": [
            "Regus", "IWG Spaces", "WeWork", "Mindspace", "Factory Berlin",
            "Betahaus", "The Office Group TOG", "Fora", "Huckletree",
            "Work.Life", "Bruntwood", "Morning Coworking", "Wojo", "Deskeo",
            "Utopicus", "Loom", "Tribes Inspiring Workplaces", "Seats2meet",
            "Lyreco", "Viking Direct", "Office Depot", "Ryman", "Bureau Vallée",
            "Bruneau", "Staples Europe", "RAJA Packaging", "DHL", "DPD",
            "Hermes Evri", "Royal Mail Click & Drop", "Chronopost", "Mondial Relay",
        ],
    },
    "gifts_personal": {
        "IT": [
            "Pandora", "Stroili Oro", "Bluespirit", "Morellato", "Swarovski",
            "Tiffany & Co.", "Cartier", "Bulgari", "Pomellato", "Dodo",
            "Nomination", "Trollbeads", "Thun", "Interflora", "Colvin",
            "FloraQueen", "Cosaporto Regali", "Smartbox", "Emozione3",
            "RegalOne", "Wonderbox", "Gift Card Esselunga", "Gift Card Amazon",
            "Yankee Candle", "L'Erbolario Regali", "Venchi Regali",
            "Baci Perugina Shop", "Fioraio Fioreria", "Gioielleria Artigiana",
            "Bomboniere Matrimonio", "Lista Nozze",
        ],
        "EU": [
            "Interflora UK", "Bloom & Wild", "Fleurop", "Freddie's Flowers",
            "Moonpig", "Funky Pigeon", "Thortful", "Card Factory", "Clintons",
            "Paperchase", "Hallmark", "MyDays", "Jochen Schweizer", "Cheerz",
            "Photobox", "CEWE Photobook", "Tous", "Pandora", "Swarovski",
            "Thomas Sabo", "APM Monaco", "Rituals Gift", "Hotel Chocolat",
            "Fortnum & Mason", "Charbonnel et Walker", "Neuhaus", "Pierre Marcolini",
        ],
    },
    "gifts_charity_ngos": {
        "IT": [
            "Croce Rossa Italiana", "Medici Senza Frontiere", "Fondazione AIRC",
            "Fondazione Telethon", "Save the Children Italia", "UNICEF Italia",
            "Emergency ONG", "WWF Italia", "Greenpeace Italia",
            "Amnesty International Italia", "Caritas Italiana", "Banco Alimentare",
            "Lega del Filo d'Oro", "AIL Associazione Italiana Leucemie", "LILT",
            "ActionAid Italia", "Oxfam Italia", "Cesvi", "Comunità di Sant'Egidio",
            "FAI Fondo Ambiente Italiano", "Fondazione Umberto Veronesi",
            "VIDAS", "Dynamo Camp", "ENPA Protezione Animali", "LAV",
            "Wikimedia Italia", "GoFundMe", "Rete del Dono", "Buonacausa",
            "Offerta Parrocchiale",
        ],
        "EU": [
            "British Red Cross", "Cancer Research UK", "Oxfam", "Macmillan Cancer Support",
            "Barnardo's", "Save the Children UK", "NSPCC", "RSPCA", "Dogs Trust",
            "Marie Curie", "Age UK", "British Heart Foundation",
            "Médecins Sans Frontières", "Croix-Rouge française", "Secours Populaire",
            "Restos du Cœur", "Fondation de France", "Institut Pasteur",
            "Deutsche Krebshilfe", "Deutsches Rotes Kreuz", "Ärzte ohne Grenzen",
            "NabU", "BUND", "Cruz Roja Española", "Cáritas Española",
            "Rode Kruis", "KWF Kankerbestrijding", "Artsen zonder Grenzen",
            "JustGiving", "GoFundMe", "Wikipedia Wikimedia Foundation",
        ],
    },
    "vices_tobacco": {
        "IT": [
            "Tabaccheria", "Rivendita Tabacchi", "Tabacchi & Valori Bollati",
            "Tabacchi Lotto", "IQOS Store", "Philip Morris Italia", "Ploom Store",
            "Glo Store", "Puff Store", "Svapo Store", "SvapoWeb", "Vaporart",
            "Flavourart", "Kiwi Vapor", "Smoke Store", "La Tabaccheria",
            "CBD Shop", "Canapa Light Store", "Amsterdam Weed Shop",
            "Distribuzione Automatica Tabacchi",
        ],
        "EU": [
            "Tabac Presse", "Civette Tabac", "Le Petit Vapoteur", "Clopinette",
            "Tabak Trafik", "Tabakwaren", "Wolsdorff Tobacco", "Riccardo E-Zigaretten",
            "Dampfplanet", "Estanco Tabacos", "Vaporoso", "VPZ", "Totally Wicked",
            "Vape Club", "Evapo", "Primera Tabak", "Coffeeshop Amsterdam",
            "Kiosk Tabak", "Smokehouse",
        ],
    },
    "vices_lottery_betting": {
        "IT": [
            "Sisal", "Sisal Matchpoint", "Snai", "Lottomatica", "Better Lottomatica",
            "GoldBet", "Eurobet", "Planetwin365", "Stanleybet", "Bet365",
            "PokerStars", "888casino", "888sport", "William Hill", "Betfair",
            "Bwin", "Unibet", "LeoVegas", "StarCasinò", "AdmiralBet",
            "SuperEnalotto", "Gratta e Vinci", "10eLotto", "MillionDay",
            "Lotteria Italia", "VinciCasa", "Totocalcio", "Bingo Hall",
            "Casinò di Venezia", "Casinò di Sanremo", "Casinò di Campione",
            "Saint-Vincent Resort & Casino",
        ],
        "EU": [
            "FDJ Française des Jeux", "PMU", "Winamax", "Betclic", "Parions Sport",
            "Tipico", "Bwin Germany", "Lotto.de", "Tipp24", "Lottoland",
            "ONCE Lotería", "Loterías y Apuestas del Estado", "Codere", "Sportium",
            "The National Lottery UK", "Camelot", "Paddy Power", "Betfred",
            "Ladbrokes", "Coral", "Sky Bet", "Sky Vegas", "Betway", "888 Holdings",
            "Staatsloterij", "Nederlandse Loterij", "TOTO Sport", "Unibet",
            "Nationale Loterij Belgium", "Swisslos", "Loterie Romande",
            "Österreichische Lotterien", "Win2day", "STS Zakłady Bukmacherskie",
        ],
    },
    "income_salary": {
        "IT": [
            "Accredito Stipendio", "Emolumenti Mensili", "Bonifico Stipendio",
            "Pagamento Retribuzione", "Paga Mensile Dipendente", "Saldo Competenze",
            "Tredicesima Mensilità", "Quattordicesima Mensilità",
            "Premio di Produzione Aziendale", "Bonus Welfare Aziendale",
            "Rimborso Trasferta Dipendente", "Pensione INPS",
            "Assegno Unico Universale INPS", "NASpI Indennità Disoccupazione",
            "Cassa Integrazione Guadagni", "TFR Liquidazione Fine Rapporto",
            "Saldo Fattura Cliente", "Incasso Parcella Professionale",
            "Compenso Collaborazione Occasionale", "Diritti d'Autore SIAE",
            "Dividendo Azionario", "Cedola BTP Titoli di Stato",
            "Interessi Attivi Conto Deposito", "Affitto Attivo Percepito",
        ],
        "EU": [
            "Payroll Direct Deposit", "Salary Payment", "Monthly Payroll",
            "Gehaltszahlung", "Lohn und Gehalt", "Überweisung Gehalt",
            "Virement Salaire", "Paie Mensuelle", "Bulletin de Salaire",
            "Pago Nómina", "Transferencia Nómina", "Salarisbetaling",
            "Loonbetaling", "Deel Payroll", "Remote.com Payroll",
            "Gusto Payroll", "Rippling Payroll", "Oyster HR Payroll",
            "ADP Payroll", "Workday Payroll", "State Pension Credit",
            "Dividend Payout", "Interest Credit Savings",
        ],
    },
    "income_refunds_cashback": {
        "IT": [
            "Rimborso Amazon", "Reso Amazon EU", "Rimborso PayPal",
            "Satispay Cashback", "Cashback American Express", "Revolut Cashback",
            "Trade Republic Saveback", "BBVA Gran Cashback", "ING Cashback",
            "Rimborso Zalando", "Rimborso Zara", "Rimborso Booking.com",
            "Rimborso Airbnb", "Rimborso Ryanair", "Rimborso EasyJet",
            "Rimborso Trenitalia", "Rimborso Italo", "Rimborso TicketOne",
            "Rimborso Fiscale Agenzia Entrate", "Rimborso 730 IRPEF",
            "Rimborso Bolletta Luce Gas", "Rimborso Assicurativo Sinistro",
            "Storno Operazione POS", "Chargeback Contestazione Carta",
            "Beruby Cashback", "LetyShops", "BestShopping Cashback",
            "Global Blue Tax Refund", "Planet Tax Free Refund",
        ],
        "EU": [
            "TopCashback", "Quidco", "iGraal", "Poulpeo", "Widilo",
            "Shoop.de", "Cashback World", "Rakuten Cashback", "Honey Gold",
            "Revolut RevPoints Cashback", "Monzo Cashback", "Chase UK Cashback",
            "Amazon EU Refund", "PayPal Dispute Refund", "Klarna Refund",
            "Global Blue Tax Free", "Planet Payment Tax Refund",
            "HMRC Tax Rebate", "Finanzamt Steuererstattung",
            "DGFiP Remboursement Impôts", "Card Chargeback Credit",
        ],
    },
    "income_resale_secondhand": {
        "IT": [
            "Vinted", "Vinted Italia", "Vinted Wallet Payout", "Subito.it",
            "TuttoSubito", "Wallapop", "eBay Vendite", "Vestiaire Collective",
            "Depop", "Chrono24 Payout", "StockX Payout", "Catawiki Payout",
            "Grailed", "Swappie Vendita Usato", "Back Market Trade-In",
            "Refurbed Trade-In", "Rebuy", "Momox", "Libraccio Vendita Usato",
            "Mercatopoli Conto Vendita", "Compro Oro Valutazione",
            "Vendita Crypto Revolut", "Directa SIM Vendita Titoli",
        ],
        "EU": [
            "Vinted Payout", "Leboncoin Paiement", "Kleinanzeigen Direkt Kaufen",
            "Marktplaats Gelijk Oversteken", "Milanuncios Express", "Wallapop",
            "Gumtree Payout", "Shpock", "Ricardo.ch", "Sellpy", "Momox.de",
            "Rebuy.de", "ZOXS", "MusicMagpie", "CeX Voucher Cash",
            "Back Market Seller", "Vestiaire Collective", "Depop Payments",
            "eBay Managed Payments", "Etsy Seller Payout", "OLX Przesyłki",
            "Tradera", "Tori.fi", "2dehands",
        ],
    },
}

# Fallback Italian province capitals in case both MIMIT and ISTAT fail offline
FALLBACK_IT_LOCATIONS: list[dict[str, str]] = [
    {"comune": c, "provincia": p}
    for c, p in [
        ("AGRIGENTO", "AG"), ("ALESSANDRIA", "AL"), ("ANCONA", "AN"), ("AOSTA", "AO"),
        ("AREZZO", "AR"), ("ASCOLI PICENO", "AP"), ("ASTI", "AT"), ("AVELLINO", "AV"),
        ("BARI", "BA"), ("BARLETTA", "BT"), ("BELLUNO", "BL"), ("BENEVENTO", "BN"),
        ("BERGAMO", "BG"), ("BIELLA", "BI"), ("BOLOGNA", "BO"), ("BOLZANO", "BZ"),
        ("BRESCIA", "BS"), ("BRINDISI", "BR"), ("CAGLIARI", "CA"), ("CALTANISSETTA", "CL"),
        ("CAMPOBASSO", "CB"), ("CARBONIA", "SU"), ("CASERTA", "CE"), ("CATANIA", "CT"),
        ("CATANZARO", "CZ"), ("CHIETI", "CH"), ("COMO", "CO"), ("COSENZA", "CS"),
        ("CREMONA", "CR"), ("CROTONE", "KR"), ("CUNEO", "CN"), ("ENNA", "EN"),
        ("FERMO", "FM"), ("FERRARA", "FE"), ("FIRENZE", "FI"), ("FOGGIA", "FG"),
        ("FORLÌ", "FC"), ("FROSINONE", "FR"), ("GENOVA", "GE"), ("GORIZIA", "GO"),
        ("GROSSETO", "GR"), ("IMPERIA", "IM"), ("ISERNIA", "IS"), ("L'AQUILA", "AQ"),
        ("LA SPEZIA", "SP"), ("LATINA", "LT"), ("LECCE", "LE"), ("LECCO", "LC"),
        ("LIVORNO", "LI"), ("LODI", "LO"), ("LUCCA", "LU"), ("MACERATA", "MC"),
        ("MANTOVA", "MN"), ("MASSA", "MS"), ("MATERA", "MT"), ("MESSINA", "ME"),
        ("MILANO", "MI"), ("MODENA", "MO"), ("MONZA", "MB"), ("NAPOLI", "NA"),
        ("NOVARA", "NO"), ("NUORO", "NU"), ("ORISTANO", "OR"), ("PADOVA", "PD"),
        ("PALERMO", "PA"), ("PARMA", "PR"), ("PAVIA", "PV"), ("PERUGIA", "PG"),
        ("PESARO", "PU"), ("PESCARA", "PE"), ("PIACENZA", "PC"), ("PISA", "PI"),
        ("PISTOIA", "PT"), ("PORDENONE", "PN"), ("POTENZA", "PZ"), ("PRATO", "PO"),
        ("RAGUSA", "RG"), ("RAVENNA", "RA"), ("REGGIO DI CALABRIA", "RC"),
        ("REGGIO NELL'EMILIA", "RE"), ("RIETI", "RI"), ("RIMINI", "RN"), ("ROMA", "RM"),
        ("ROVIGO", "RO"), ("SALERNO", "SA"), ("SASSARI", "SS"), ("SAVONA", "SV"),
        ("SIENA", "SI"), ("SIRACUSA", "SR"), ("SONDRIO", "SO"), ("TARANTO", "TA"),
        ("TERAMO", "TE"), ("TERNI", "TR"), ("TORINO", "TO"), ("TRAPANI", "TP"),
        ("TRENTO", "TN"), ("TREVISO", "TV"), ("TRIESTE", "TS"), ("UDINE", "UD"),
        ("VARESE", "VA"), ("VENEZIA", "VE"), ("VERBANIA", "VB"), ("VERCELLI", "VC"),
        ("VERONA", "VR"), ("VIBO VALENTIA", "VV"), ("VICENZA", "VI"), ("VITERBO", "VT"),
    ]
]


def fetch_url_bytes(
    url: str,
    timeout: int = 45,
    retries: int = 3,
    backoff: float = 2.0,
) -> bytes:
    """Download URL bytes using Python stdlib with IPv4 preference and retry/backoff."""
    orig_getaddrinfo = socket.getaddrinfo

    def _prefer_ipv4(*args: Any, **kwargs: Any) -> list[Any]:
        res = orig_getaddrinfo(*args, **kwargs)
        ipv4 = [r for r in res if r[0] == socket.AF_INET]
        return ipv4 or res

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            socket.getaddrinfo = _prefer_ipv4
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "DecisionalModelExpenses/1.0 (OpenData Scraper)",
                    "Accept": "*/*",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            last_exc = exc
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(backoff * attempt)
        finally:
            socket.getaddrinfo = orig_getaddrinfo

    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_exc}")


def is_clean_latin_name(name: str) -> bool:
    """Return True if merchant name is non-empty and uses Latin/common symbols only."""
    if not name or len(name.strip()) < 2:
        return False
    has_letter = False
    for ch in name:
        if ch.isalpha():
            has_letter = True
            uname = unicodedata.name(ch, "")
            if "LATIN" not in uname:
                return False
    return has_letter


def clean_whitespace(text: str) -> str:
    """Collapse tabs/newlines/multiple spaces into single spaces."""
    return " ".join(text.split()).strip()


def normalize_location_key(comune: str, provincia: str) -> tuple[str, str]:
    """Accent-stripped alphanumeric key for deduplicating municipality spellings."""
    nfkd = unicodedata.normalize("NFKD", comune)
    stripped = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    cleaned = re.sub(r"[^A-Z0-9]+", " ", stripped.upper()).strip()
    return cleaned, provincia.upper().strip()


def _extract_country_codes(items: list[Any]) -> set[str]:
    """Extract normalized 2/3-letter location codes from NSI include/exclude lists."""
    codes: set[str] = set()
    for entry in items:
        if not isinstance(entry, str):
            continue
        base = entry.lower().split(".", 1)[0].split("-", 1)[0].strip()
        if base == "fx":
            base = "fr"
        elif base == "uk":
            base = "gb"
        if base:
            codes.add(base)
    return codes


def _clean_nsi_name(tree: str, item: dict[str, Any]) -> str:
    """Extract cleanest Latin merchant name from an NSI item."""
    tags = item.get("tags") or {}
    display = clean_whitespace(str(item.get("displayName") or ""))

    if tree == "brands":
        candidates = [
            tags.get("name:it"),
            tags.get("brand:it"),
            tags.get("name"),
            tags.get("brand"),
            tags.get("name:en"),
            display,
        ]
    elif tree == "operators":
        candidates = [
            tags.get("operator:it"),
            tags.get("operator"),
            tags.get("name:it"),
            tags.get("name"),
            display,
        ]
    else:  # transit
        candidates = [
            tags.get("network:it"),
            tags.get("network"),
            tags.get("operator"),
            tags.get("name"),
            display,
        ]

    for cand in candidates:
        if not cand:
            continue
        val = clean_whitespace(str(cand))
        # Strip NSI country/group disambiguators at end of displayName
        val = re.sub(
            r"\s*\((?:Italia|Italy|Europe|Aldi Süd group|Aldi Nord|UK|GB|France|España|Deutschland)\)$",
            "",
            val,
            flags=re.IGNORECASE,
        ).strip()
        if is_clean_latin_name(val):
            return val
    return ""


def scrape_nsi(nsi_url: str = NSI_URL) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Download and parse OpenStreetMap NSI into micro-category IT/EU merchant lists."""
    extracted: dict[str, dict[str, list[str]]] = {
        m: {"IT": [], "EU": []} for m in ALL_MICRO_IDS
    }
    stats: dict[str, Any] = {
        "url": nsi_url,
        "status": "ok",
        "nsi_categories_total": 0,
        "osm_keys_mapped": 0,
        "items_it": 0,
        "items_eu": 0,
        "items_global_matched": 0,
    }

    try:
        raw_bytes = fetch_url_bytes(nsi_url, timeout=60, retries=3)
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        logger.error("NSI download/parse failed (%s); using fallback only.", exc)
        stats["status"] = f"fallback_error: {exc}"
        return extracted, stats

    nsi_root = payload.get("nsi", payload) if isinstance(payload, dict) else {}
    if not isinstance(nsi_root, dict):
        stats["status"] = "invalid_schema"
        return extracted, stats

    stats["nsi_categories_total"] = len(nsi_root)
    mapped_osm_pairs: set[str] = set()

    for full_key, entry in nsi_root.items():
        parts = full_key.split("/")
        if len(parts) < 3 or not isinstance(entry, dict):
            continue
        tree = parts[0]
        osm_pair = f"{parts[-2]}/{parts[-1]}"

        if tree == "brands":
            micro = OSM_BRAND_TO_MICRO.get(osm_pair)
        elif tree == "operators":
            micro = OSM_OPERATOR_TO_MICRO.get(osm_pair)
        elif tree == "transit":
            micro = OSM_TRANSIT_TO_MICRO.get(osm_pair)
        else:
            micro = None

        if not micro:
            continue

        mapped_osm_pairs.add(osm_pair)
        for item in entry.get("items", []):
            if not isinstance(item, dict):
                continue
            ls = item.get("locationSet") or {}
            inc_codes = _extract_country_codes(ls.get("include") or [])
            exc_codes = _extract_country_codes(ls.get("exclude") or [])

            name = _clean_nsi_name(tree, item)
            if not name:
                continue

            lower_name = name.lower()
            # Avoid polluting EV charging, post offices, and car wash with supermarkets/fuel/couriers
            if osm_pair in {"amenity/charging_station", "man_made/charge_point"}:
                if any(ret in lower_name for ret in CHARGING_EXCLUDE_RETAILERS):
                    continue
            elif osm_pair == "amenity/post_office":
                if any(ret in lower_name for ret in NON_PUBLIC_SERVICE_POST_OPERATORS):
                    continue
            elif osm_pair == "amenity/car_wash":
                if lower_name in CHARGING_EXCLUDE_RETAILERS:
                    continue

            if "it" in inc_codes and "it" not in exc_codes:
                extracted[micro]["IT"].append(name)
                stats["items_it"] += 1
            elif any(c in EU_COUNTRY_CODES and c not in exc_codes for c in inc_codes):
                extracted[micro]["EU"].append(name)
                stats["items_eu"] += 1
            elif "001" in inc_codes and "it" not in exc_codes:
                if lower_name in GLOBAL_RELEVANT_BRANDS:
                    extracted[micro]["EU"].append(name)
                    stats["items_global_matched"] += 1

    stats["osm_keys_mapped"] = len(mapped_osm_pairs)
    logger.info(
        "NSI parsed: %d mapped OSM keys | IT=%d | EU=%d | Global001=%d",
        stats["osm_keys_mapped"],
        stats["items_it"],
        stats["items_eu"],
        stats["items_global_matched"],
    )
    return extracted, stats


def _clean_mimit_gestore(raw: str) -> str:
    """Clean a MIMIT Gestore corporate name."""
    val = clean_whitespace(raw).strip(" *\"'`")
    if not val or len(val) < 4:
        return ""
    lower = val.lower()
    if "prezzibenzina" in lower or "http" in lower or "@" in lower:
        return ""
    if sum(ch.isalpha() for ch in val) < 3:
        return ""
    return val


def _clean_mimit_bandiera(raw: str) -> str:
    """Clean a MIMIT fuel brand (Bandiera)."""
    val = clean_whitespace(raw).strip(" *\"'`")
    if not val or len(val) < 2:
        return ""
    lower = val.lower()
    if "non selezionata" in lower or lower in {"nessuna", "n/a", "na", "-", "--"}:
        return ""
    if val.replace(".", "").isdigit():
        return ""
    return val


def _clean_mimit_impianto(raw: str) -> str:
    """Keep informative station names while filtering internal station IDs/codes."""
    val = clean_whitespace(raw).strip(" *\"'`")
    if not val or len(val) < 6:
        return ""
    lower = val.lower()
    if "prezzibenzina" in lower or "http" in lower:
        return ""
    # Skip short alphanumeric station codes like "AG021", "PV1234", "19829 AGRIGENTO"
    if re.fullmatch(r"[A-Z]{0,4}\d{2,6}", val, flags=re.IGNORECASE):
        return ""
    if re.match(r"^\d{3,6}\s+[A-Z'\s-]+$", val, flags=re.IGNORECASE):
        return ""
    if sum(ch.isalpha() for ch in val) < 5:
        return ""
    return val


def scrape_mimit_and_locations(
    mimit_url: str = MIMIT_URL,
    istat_url: str = ISTAT_COMUNI_URL,
    max_gestori: int = 4000,
    max_impianti: int = 500,
) -> tuple[list[str], list[dict[str, str]], dict[str, Any], dict[str, Any]]:
    """Scrape MIMIT fuel registry + Italian municipalities enriched with ISTAT."""
    fuel_merchants: list[str] = []
    locations: list[dict[str, str]] = []
    mimit_comuni: set[tuple[str, str]] = set()
    istat_comuni: set[tuple[str, str]] = set()

    mimit_stats: dict[str, Any] = {
        "url": mimit_url,
        "status": "ok",
        "extraction_date": None,
        "rows_parsed": 0,
        "bandiere_count": 0,
        "gestori_total_unique": 0,
        "gestori_selected": 0,
        "impianti_selected": 0,
        "mimit_comuni_unique": 0,
    }
    loc_stats: dict[str, Any] = {
        "mimit_url": mimit_url,
        "istat_url": istat_url,
        "istat_status": "ok",
        "mimit_comuni_count": 0,
        "istat_comuni_count": 0,
        "total_locations": 0,
        "total_provinces": 0,
    }

    # 1. MIMIT CSV
    try:
        raw_mimit = fetch_url_bytes(mimit_url, timeout=60, retries=3).decode(
            "utf-8", errors="replace"
        )
        lines = raw_mimit.splitlines()
        if lines and lines[0].lower().startswith("estrazione del"):
            mimit_stats["extraction_date"] = lines[0].split()[-1].strip()
            data_lines = lines[2:] if len(lines) > 2 else []
        else:
            data_lines = lines[1:] if len(lines) > 1 else []

        bandiere_counter: Counter[str] = Counter()
        gestori_counter: Counter[str] = Counter()
        impianti_set: set[str] = set()

        for line in data_lines:
            if not line.strip():
                continue
            parts = line.split("|")
            if len(parts) < 10:
                continue
            mimit_stats["rows_parsed"] += 1

            # Right-index municipality/province so rare embedded '|' in Nome Impianto
            # never shifts Comune/Provincia out of alignment.
            prov = clean_whitespace(parts[-3]).upper()
            com = clean_whitespace(parts[-4]).upper()
            if (
                len(prov) == 2
                and prov.isalpha()
                and len(com) >= 2
                and not any(ch.isdigit() for ch in com)
                and not re.match(r"^(VIA|PIAZZA|VIALE|CORSO|LARGO|STR\.|CONTRADA)\s", com)
            ):
                mimit_comuni.add((com, prov))

            gestore = _clean_mimit_gestore(parts[1])
            bandiera = _clean_mimit_bandiera(parts[2])
            impianto = _clean_mimit_impianto(parts[4])

            if bandiera:
                bandiere_counter[bandiera] += 1
            if gestore:
                gestori_counter[gestore] += 1
            if impianto and len(impianti_set) < max_impianti * 3:
                impianti_set.add(impianto)

        # Keep all clean bandiere, frequency-prioritized + deterministic sample of gestori
        bandiere_list = [b for b, _ in bandiere_counter.most_common()]
        gestori_ranked = [g for g, _ in gestori_counter.most_common()]
        if len(gestori_ranked) > max_gestori:
            head_count = min(1500, max_gestori)
            head = gestori_ranked[:head_count]
            tail = sorted(gestori_ranked[head_count:])
            rng = random.Random(42)
            tail_sample = rng.sample(tail, max_gestori - head_count)
            gestori_selected = head + sorted(tail_sample)
        else:
            gestori_selected = gestori_ranked

        rng_imp = random.Random(42)
        impianti_sorted = sorted(impianti_set)
        if len(impianti_sorted) > max_impianti:
            impianti_selected = sorted(rng_imp.sample(impianti_sorted, max_impianti))
        else:
            impianti_selected = impianti_sorted

        fuel_merchants.extend(bandiere_list)
        fuel_merchants.extend(gestori_selected)
        fuel_merchants.extend(impianti_selected)

        mimit_stats["bandiere_count"] = len(bandiere_list)
        mimit_stats["gestori_total_unique"] = len(gestori_counter)
        mimit_stats["gestori_selected"] = len(gestori_selected)
        mimit_stats["impianti_selected"] = len(impianti_selected)
        mimit_stats["mimit_comuni_unique"] = len(mimit_comuni)
        loc_stats["mimit_comuni_count"] = len(mimit_comuni)
        logger.info(
            "MIMIT parsed: %d rows | %d comuni | %d bandiere | %d/%d gestori | %d impianti",
            mimit_stats["rows_parsed"],
            len(mimit_comuni),
            len(bandiere_list),
            len(gestori_selected),
            len(gestori_counter),
            len(impianti_selected),
        )
    except Exception as exc:
        logger.error("MIMIT scraping failed (%s); falling back to curated locations.", exc)
        mimit_stats["status"] = f"fallback_error: {exc}"

    # 2. ISTAT official municipalities enrichment (~7,896 comuni across 107 provinces)
    try:
        raw_istat_bytes = fetch_url_bytes(istat_url, timeout=30, retries=3)
        raw_istat = raw_istat_bytes.decode("cp1252", errors="replace")
        reader = csv.reader(io.StringIO(raw_istat), delimiter=";")
        rows = list(reader)
        for row in rows[1:]:
            if len(row) <= 14:
                continue
            com = clean_whitespace(row[6] or row[5]).upper()
            prov = clean_whitespace(row[14]).upper()
            if len(prov) == 2 and prov.isalpha() and len(com) >= 2:
                istat_comuni.add((com, prov))
        loc_stats["istat_comuni_count"] = len(istat_comuni)
        logger.info("ISTAT Comuni loaded: %d official municipalities.", len(istat_comuni))
    except Exception as exc:
        logger.warning("ISTAT Comuni enrichment failed (%s); using MIMIT comuni only.", exc)
        loc_stats["istat_status"] = f"fallback_error: {exc}"

    # Merge ISTAT + MIMIT deduplicating accent variants (prefer ISTAT official spelling)
    merged_map: dict[tuple[str, str], tuple[str, str]] = {}
    for com, prov in sorted(mimit_comuni):
        merged_map[normalize_location_key(com, prov)] = (com, prov)
    for com, prov in sorted(istat_comuni):
        merged_map[normalize_location_key(com, prov)] = (com, prov)

    if not merged_map:
        locations = list(FALLBACK_IT_LOCATIONS)
        loc_stats["istat_status"] = "emergency_fallback"
    else:
        locations = [
            {"comune": com, "provincia": prov}
            for com, prov in sorted(merged_map.values(), key=lambda x: (x[1], x[0]))
        ]

    provinces = sorted({loc["provincia"] for loc in locations})
    loc_stats["total_locations"] = len(locations)
    loc_stats["total_provinces"] = len(provinces)
    return fuel_merchants, locations, mimit_stats, loc_stats


NSI_CLAIM_ORDER: list[str] = [
    # Utilities, telecom, public/gov, charity, finance/insurance claim first
    "home_energy_gas",
    "home_water_waste",
    "home_internet_phone",
    "taxes_income_property",
    "taxes_public_services",
    "gifts_charity_ngos",
    "financial_loans_installments",
    "financial_insurance_pension",
    "financial_bank_fees",
    # Primary transit, parking, ride sharing, lodging, travel
    "transport_public_transit",
    "transport_toll_parking",
    "transport_ride_sharing",
    "travel_car_rental",
    "travel_lodging",
    "travel_attractions_tours",
    # Specialized health, family, pets, sport, leisure, work, vices, gifts
    "health_pharmacy",
    "health_dentist_optics",
    "health_medical_visits",
    "health_personal_grooming",
    "family_education_school",
    "family_baby_toys",
    "family_pets_care",
    "sport_gym_memberships",
    "sport_equipment_wear",
    "sport_wellness_spa",
    "leisure_cinema_theatre_events",
    "leisure_books_culture",
    "leisure_gaming",
    "work_courses_training",
    "work_office_coworking",
    "vices_tobacco",
    "vices_lottery_betting",
    "gifts_personal",
    # Core retail & food & fuel (groceries/fuel claim before car_wash/marketplace)
    "food_groceries",
    "transport_fuel_ev",
    "food_bars_cafes",
    "food_restaurants",
    "shopping_clothing_shoes",
    "shopping_electronics",
    "shopping_home_furniture",
    "home_maintenance_diy",
    "shopping_general_marketplace",
    "transport_vehicle_insurance_tax",
] + [
    m for m in ALL_MICRO_IDS
    if m not in {
        "home_energy_gas", "home_water_waste", "home_internet_phone",
        "taxes_income_property", "taxes_public_services", "gifts_charity_ngos",
        "financial_loans_installments", "financial_insurance_pension", "financial_bank_fees",
        "transport_public_transit", "transport_toll_parking", "transport_ride_sharing",
        "travel_car_rental", "travel_lodging", "travel_attractions_tours",
        "health_pharmacy", "health_dentist_optics", "health_medical_visits",
        "health_personal_grooming", "family_education_school", "family_baby_toys",
        "family_pets_care", "sport_gym_memberships", "sport_equipment_wear",
        "sport_wellness_spa", "leisure_cinema_theatre_events", "leisure_books_culture",
        "leisure_gaming", "work_courses_training", "work_office_coworking",
        "vices_tobacco", "vices_lottery_betting", "gifts_personal",
        "food_groceries", "transport_fuel_ev", "food_bars_cafes", "food_restaurants",
        "shopping_clothing_shoes", "shopping_electronics", "shopping_home_furniture",
        "home_maintenance_diy", "shopping_general_marketplace", "transport_vehicle_insurance_tax",
    }
]


def deduplicate_merchants(
    nsi_data: dict[str, dict[str, list[str]]],
    mimit_fuel: list[str],
    curated: dict[str, dict[str, list[str]]],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Merge Curated, MIMIT, and NSI catalogs with global cross-category uniqueness.

    Priority passes:
    1. Curated IT & EU across all 53 micro-categories
    2. MIMIT IT fuel brands/gestori/impianti into transport_fuel_ev
    3. NSI IT & EU ordered by NSI_CLAIM_ORDER so primary businesses claim brands
       before secondary sub-tags (e.g. supermarket fuel or car washes).
    """
    registry: dict[str, dict[str, list[str]]] = {
        m: {"IT": [], "EU": []} for m in ALL_MICRO_IDS
    }
    seen_global: set[str] = set()
    source_contrib = {"nsi": 0, "mimit": 0, "curated": 0}

    def _add_many(names: list[str], micro: str, scope: str, src_key: str) -> None:
        target = registry[micro][scope]
        for raw in names:
            cleaned = clean_whitespace(raw)
            if not cleaned or len(cleaned) < 2:
                continue
            key = cleaned.lower()
            if key in seen_global:
                continue
            seen_global.add(key)
            target.append(cleaned)
            source_contrib[src_key] += 1

    # Pass 1: Curated IT, then Curated EU
    for micro in ALL_MICRO_IDS:
        _add_many(curated.get(micro, {}).get("IT", []), micro, "IT", "curated")
    for micro in ALL_MICRO_IDS:
        _add_many(curated.get(micro, {}).get("EU", []), micro, "EU", "curated")

    # Pass 2: MIMIT IT fuel merchants
    _add_many(mimit_fuel, "transport_fuel_ev", "IT", "mimit")

    # Pass 3: NSI IT (in canonical claim order), then NSI EU
    for micro in NSI_CLAIM_ORDER:
        _add_many(nsi_data.get(micro, {}).get("IT", []), micro, "IT", "nsi")
    for micro in NSI_CLAIM_ORDER:
        _add_many(nsi_data.get(micro, {}).get("EU", []), micro, "EU", "nsi")

    return registry, source_contrib


def build_and_save(output_dir: Path, max_gestori: int = 4000) -> None:
    """Run full scraping pipeline and write JSON artifacts to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    logger.info("Step 1/3: Fetching OpenStreetMap Name Suggestion Index (NSI)...")
    nsi_data, nsi_stats = scrape_nsi()

    logger.info("Step 2/3: Fetching MIMIT fuel stations & ISTAT Italian municipalities...")
    mimit_fuel, locations, mimit_stats, loc_stats = scrape_mimit_and_locations(
        max_gestori=max_gestori
    )

    logger.info("Step 3/3: Merging with curated 53-micro catalog & validating...")
    registry, source_contrib = deduplicate_merchants(
        nsi_data=nsi_data,
        mimit_fuel=mimit_fuel,
        curated=CURATED_CATALOG,
    )

    # Validation checks
    missing_micros = [m for m in ALL_MICRO_IDS if m not in registry]
    empty_micros = [
        m for m in ALL_MICRO_IDS
        if not registry[m]["IT"] or not registry[m]["EU"]
    ]
    if missing_micros or empty_micros:
        raise RuntimeError(
            f"Taxonomy validation failed: missing={missing_micros}, empty={empty_micros}"
        )

    per_micro_counts = {
        m: {
            "IT": len(registry[m]["IT"]),
            "EU": len(registry[m]["EU"]),
            "total": len(registry[m]["IT"]) + len(registry[m]["EU"]),
        }
        for m in ALL_MICRO_IDS
    }
    total_it = sum(v["IT"] for v in per_micro_counts.values())
    total_eu = sum(v["EU"] for v in per_micro_counts.values())

    merchants_payload = {
        "metadata": {
            "generated_at": generated_at,
            "taxonomy": {
                "macro_categories": len(CANONICAL_TAXONOMY),
                "micro_categories": len(ALL_MICRO_IDS),
                "macro_to_micro": CANONICAL_TAXONOMY,
            },
            "sources": {
                "nsi": nsi_stats,
                "mimit": mimit_stats,
                "curated": {"status": "ok"},
                "unique_merchants_by_source": source_contrib,
            },
            "totals": {
                "total_merchants": total_it + total_eu,
                "total_it": total_it,
                "total_eu": total_eu,
                "per_micro_counts": per_micro_counts,
            },
        },
        "merchants": registry,
    }

    locations_payload = {
        "metadata": {
            "generated_at": generated_at,
            **loc_stats,
            "mimit_extraction_date": mimit_stats.get("extraction_date"),
        },
        "locations": locations,
    }

    merchants_path = output_dir / "merchants_registry.json"
    locations_path = output_dir / "italian_locations.json"

    merchants_path.write_text(
        json.dumps(merchants_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    locations_path.write_text(
        json.dumps(locations_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info("Saved %s (%d bytes)", merchants_path, merchants_path.stat().st_size)
    logger.info("Saved %s (%d bytes)", locations_path, locations_path.stat().st_size)
    logger.info(
        "Summary: %d micro-categories covered | Total unique merchants=%d (IT=%d, EU=%d) | Locations=%d (%d provinces)",
        len(per_micro_counts),
        total_it + total_eu,
        total_it,
        total_eu,
        loc_stats["total_locations"],
        loc_stats["total_provinces"],
    )
    logger.info("Unique contributions by source: %s", source_contrib)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape open data (OSM NSI, MIMIT, ISTAT) and build merchant registry."
    )
    default_data_dir = Path(__file__).resolve().parent.parent / "data"
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_data_dir,
        help="Directory where merchants_registry.json and italian_locations.json are written.",
    )
    parser.add_argument(
        "--max-gestori",
        type=int,
        default=4000,
        help="Maximum unique MIMIT fuel operator corporate names (Gestori) to include.",
    )
    args = parser.parse_args()
    build_and_save(output_dir=args.output_dir, max_gestori=args.max_gestori)


if __name__ == "__main__":
    main()
