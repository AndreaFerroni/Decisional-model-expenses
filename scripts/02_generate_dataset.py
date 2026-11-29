#!/usr/bin/env python3
"""Synthetic & Open-Data Bank Transaction Dataset Generator (15 Macro x 53 Micro, v1.0).

Improvements in v1.0:
1. Tiered / Zipfian merchant sampling (65% Tier-1 flagship IT/EU brands, 20% Tier-2
   secondary OSM NSI chains, 15% Tier-3 local Ragioni Sociali / balanced MIMIT
   fuel operators) — eliminates uniform dilution and MIMIT corporate suffix bias.
2. ~25% Bare / Minimal Fintech templates ("Lidl", "iliad", "Eni", "Preply",
   "Booking.com*AMSTERDAM", "To Finanzamt") across all consumer categories, plus
   channel prefix de-correlation (POS, SDD, PayPal, Stripe, Google, Apple Pay,
   Satispay, SumUp, Klarna) and strengthened Hard Negatives.
3. Dual-Regime Validation & Test Evaluation (80k train / 10k val / 10k test):
   - test_seen_brands.jsonl (5k): Tier-1 flagship brands rendered with unseen
     raw_text variations (zero exact raw_text overlap with train/val).
   - test_unseen_entities.jsonl (5k): strictly unseen Tier-2/Tier-3 entities
     (zero normalized merchant overlap with train/val).
   - test_dataset.jsonl (10k): stratified union of both test regimes.

Strictly uses Python >= 3.10 standard library only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# 1. Canonical Taxonomy: 15 Macro x 53 Micro Categories
# ---------------------------------------------------------------------------

MACRO_TO_MICROS: Dict[str, List[str]] = {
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

MICRO_TO_MACRO: Dict[str, str] = {
    micro: macro
    for macro, micros in MACRO_TO_MICROS.items()
    for micro in micros
}

ALL_MICROS: List[str] = list(MICRO_TO_MACRO.keys())

assert len(MACRO_TO_MICROS) == 15, f"Expected 15 macros, got {len(MACRO_TO_MICROS)}"
assert len(ALL_MICROS) == 53, f"Expected 53 micros, got {len(ALL_MICROS)}"

# ---------------------------------------------------------------------------
# 2. Amount Profiles & Bucket Mapping
# ---------------------------------------------------------------------------

AMOUNT_PROFILES: Dict[str, Tuple[str, float, float, float]] = {
    "food_groceries": ("OUT", 4.5, 36.0, 180.0),
    "food_restaurants": ("OUT", 12.0, 42.0, 220.0),
    "food_bars_cafes": ("OUT", 1.20, 3.80, 18.0),
    "food_delivery": ("OUT", 8.0, 22.0, 75.0),
    "home_rent_mortgage": ("OUT", 380.0, 750.0, 1800.0),
    "home_energy_gas": ("OUT", 28.0, 95.0, 420.0),
    "home_water_waste": ("OUT", 18.0, 65.0, 280.0),
    "home_internet_phone": ("OUT", 7.99, 27.90, 75.0),
    "home_maintenance_diy": ("OUT", 6.0, 45.0, 650.0),
    "home_condo_fees": ("OUT", 45.0, 130.0, 450.0),
    "transport_fuel_ev": ("OUT", 10.0, 52.0, 130.0),
    "transport_public_transit": ("OUT", 1.50, 12.0, 140.0),
    "transport_toll_parking": ("OUT", 1.20, 8.50, 85.0),
    "transport_ride_sharing": ("OUT", 3.0, 14.50, 75.0),
    "transport_vehicle_insurance_tax": ("OUT", 85.0, 340.0, 1400.0),
    "shopping_clothing_shoes": ("OUT", 12.0, 58.0, 380.0),
    "shopping_electronics": ("OUT", 15.0, 115.0, 1600.0),
    "shopping_home_furniture": ("OUT", 10.0, 68.0, 950.0),
    "shopping_general_marketplace": ("OUT", 6.0, 32.0, 350.0),
    "health_pharmacy": ("OUT", 4.50, 19.50, 120.0),
    "health_medical_visits": ("OUT", 35.0, 110.0, 450.0),
    "health_dentist_optics": ("OUT", 40.0, 160.0, 1200.0),
    "health_personal_grooming": ("OUT", 8.0, 32.0, 160.0),
    "leisure_streaming_subscriptions": ("OUT", 2.99, 12.99, 34.99),
    "leisure_cinema_theatre_events": ("OUT", 7.50, 24.0, 180.0),
    "leisure_books_culture": ("OUT", 4.50, 18.0, 85.0),
    "leisure_gaming": ("OUT", 3.99, 29.99, 120.0),
    "sport_gym_memberships": ("OUT", 19.90, 55.0, 160.0),
    "sport_equipment_wear": ("OUT", 12.0, 49.0, 320.0),
    "sport_wellness_spa": ("OUT", 25.0, 75.0, 280.0),
    "travel_flights": ("OUT", 24.0, 135.0, 950.0),
    "travel_lodging": ("OUT", 45.0, 165.0, 1200.0),
    "travel_car_rental": ("OUT", 35.0, 145.0, 680.0),
    "travel_attractions_tours": ("OUT", 8.0, 34.0, 190.0),
    "family_education_school": ("OUT", 25.0, 140.0, 1200.0),
    "family_baby_toys": ("OUT", 10.0, 36.0, 260.0),
    "family_pets_care": ("OUT", 8.0, 34.0, 220.0),
    "financial_bank_fees": ("OUT", 0.50, 4.90, 34.20),
    "financial_loans_installments": ("OUT", 25.0, 180.0, 980.0),
    "financial_insurance_pension": ("OUT", 35.0, 140.0, 750.0),
    "taxes_income_property": ("OUT", 50.0, 380.0, 3500.0),
    "taxes_fines_penalties": ("OUT", 22.0, 88.0, 450.0),
    "taxes_public_services": ("OUT", 2.0, 16.0, 160.0),
    "work_courses_training": ("OUT", 12.0, 65.0, 900.0),
    "work_software_saas": ("OUT", 3.0, 20.0, 180.0),
    "work_office_coworking": ("OUT", 9.0, 48.0, 380.0),
    "gifts_personal": ("OUT", 12.0, 45.0, 320.0),
    "gifts_charity_ngos": ("OUT", 5.0, 25.0, 200.0),
    "vices_tobacco": ("OUT", 4.50, 6.50, 35.0),
    "vices_lottery_betting": ("OUT", 2.0, 10.0, 100.0),
    "income_salary": ("IN", 900.0, 1850.0, 4500.0),
    "income_refunds_cashback": ("IN", 2.0, 28.0, 250.0),
    "income_resale_secondhand": ("IN", 6.0, 32.0, 380.0),
}

BASE_EU_AFFINITY: Dict[str, float] = {
    "food_groceries": 0.16,
    "food_restaurants": 0.16,
    "food_bars_cafes": 0.15,
    "food_delivery": 0.25,
    "home_rent_mortgage": 0.10,
    "home_energy_gas": 0.12,
    "home_water_waste": 0.06,
    "home_internet_phone": 0.16,
    "home_maintenance_diy": 0.14,
    "home_condo_fees": 0.04,
    "transport_fuel_ev": 0.18,
    "transport_public_transit": 0.20,
    "transport_toll_parking": 0.14,
    "transport_ride_sharing": 0.28,
    "transport_vehicle_insurance_tax": 0.08,
    "shopping_clothing_shoes": 0.30,
    "shopping_electronics": 0.28,
    "shopping_home_furniture": 0.22,
    "shopping_general_marketplace": 0.35,
    "health_pharmacy": 0.10,
    "health_medical_visits": 0.08,
    "health_dentist_optics": 0.10,
    "health_personal_grooming": 0.14,
    "leisure_streaming_subscriptions": 0.48,
    "leisure_cinema_theatre_events": 0.20,
    "leisure_books_culture": 0.22,
    "leisure_gaming": 0.55,
    "sport_gym_memberships": 0.16,
    "sport_equipment_wear": 0.26,
    "sport_wellness_spa": 0.18,
    "travel_flights": 0.50,
    "travel_lodging": 0.45,
    "travel_car_rental": 0.45,
    "travel_attractions_tours": 0.45,
    "family_education_school": 0.08,
    "family_baby_toys": 0.18,
    "family_pets_care": 0.18,
    "financial_bank_fees": 0.24,
    "financial_loans_installments": 0.14,
    "financial_insurance_pension": 0.12,
    "taxes_income_property": 0.05,
    "taxes_fines_penalties": 0.06,
    "taxes_public_services": 0.04,
    "work_courses_training": 0.42,
    "work_software_saas": 0.60,
    "work_office_coworking": 0.24,
    "gifts_personal": 0.18,
    "gifts_charity_ngos": 0.24,
    "vices_tobacco": 0.08,
    "vices_lottery_betting": 0.10,
    "income_salary": 0.14,
    "income_refunds_cashback": 0.32,
    "income_resale_secondhand": 0.30,
}


def amount_to_bucket(amount: float) -> str:
    """Map numeric transaction amount (EUR) to canonical magnitude bucket."""
    val = abs(float(amount))
    if val < 5.0:
        return "MICRO"
    if val < 25.0:
        return "SMALL"
    if val < 120.0:
        return "MED"
    if val < 500.0:
        return "LARGE"
    return "XL"


def sample_amount(
    micro_cat: str,
    rng: random.Random,
    override_bounds: Optional[Tuple[float, float, float]] = None,
) -> Tuple[str, float]:
    """Sample realistic log-normal transaction amount and direction for a category."""
    direction, min_amt, median_amt, max_amt = AMOUNT_PROFILES[micro_cat]
    if override_bounds is not None:
        min_amt, median_amt, max_amt = override_bounds
    mu = math.log(max(median_amt, 0.01))
    spread = math.log(max(max_amt / max(min_amt, 0.01), 1.2))
    sigma = max(0.25, min(0.95, spread / 4.0))

    val = median_amt
    for _ in range(12):
        candidate = rng.lognormvariate(mu, sigma)
        if min_amt <= candidate <= max_amt:
            val = candidate
            break
    else:
        val = max(min_amt, min(max_amt, rng.lognormvariate(mu, sigma)))

    return direction, round(val, 2)


# ---------------------------------------------------------------------------
# 3. Fallback Locations & Flagship Tier-1 Consumer Brands (53 Categories)
# ---------------------------------------------------------------------------

FALLBACK_LOCATIONS: List[Dict[str, str]] = [
    {"comune": "Milano", "provincia": "MI"},
    {"comune": "Roma", "provincia": "RM"},
    {"comune": "Torino", "provincia": "TO"},
    {"comune": "Napoli", "provincia": "NA"},
    {"comune": "Bologna", "provincia": "BO"},
    {"comune": "Firenze", "provincia": "FI"},
    {"comune": "Venezia", "provincia": "VE"},
    {"comune": "Palermo", "provincia": "PA"},
    {"comune": "Bari", "provincia": "BA"},
    {"comune": "Genova", "provincia": "GE"},
    {"comune": "Verona", "provincia": "VR"},
    {"comune": "Padova", "provincia": "PD"},
    {"comune": "Bergamo", "provincia": "BG"},
    {"comune": "Brescia", "provincia": "BS"},
    {"comune": "Catania", "provincia": "CT"},
    {"comune": "Cagliari", "provincia": "CA"},
    {"comune": "Trieste", "provincia": "TS"},
    {"comune": "Trento", "provincia": "TN"},
    {"comune": "Bolzano", "provincia": "BZ"},
    {"comune": "Parma", "provincia": "PR"},
    {"comune": "Modena", "provincia": "MO"},
    {"comune": "Reggio Emilia", "provincia": "RE"},
    {"comune": "Perugia", "provincia": "PG"},
    {"comune": "Ancona", "provincia": "AN"},
    {"comune": "Pescara", "provincia": "PE"},
    {"comune": "Lecce", "provincia": "LE"},
    {"comune": "Salerno", "provincia": "SA"},
    {"comune": "Monza", "provincia": "MB"},
    {"comune": "Como", "provincia": "CO"},
    {"comune": "Varese", "provincia": "VA"},
    {"comune": "Treviso", "provincia": "TV"},
    {"comune": "Vicenza", "provincia": "VI"},
    {"comune": "Udine", "provincia": "UD"},
    {"comune": "Rimini", "provincia": "RN"},
    {"comune": "Pisa", "provincia": "PI"},
    {"comune": "Livorno", "provincia": "LI"},
]

EU_LOCATIONS: List[Tuple[str, str]] = [
    ("BERLIN", "DE"),
    ("MUNICH", "DE"),
    ("FRANKFURT", "DE"),
    ("HAMBURG", "DE"),
    ("PARIS", "FR"),
    ("LYON", "FR"),
    ("MADRID", "ES"),
    ("BARCELONA", "ES"),
    ("AMSTERDAM", "NL"),
    ("ROTTERDAM", "NL"),
    ("DUBLIN", "IE"),
    ("LUXEMBOURG", "LU"),
    ("STOCKHOLM", "SE"),
    ("VIENNA", "AT"),
    ("SALZBURG", "AT"),
    ("BRUSSELS", "BE"),
    ("LISBON", "PT"),
    ("ZURICH", "CH"),
    ("COPENHAGEN", "DK"),
    ("PRAGUE", "CZ"),
    ("WARSAW", "PL"),
    ("VILNIUS", "LT"),
    ("LONDON", "UK"),
]

# Tier-1 flagship household brands across all 53 micro categories (IT & EU).
# All of these appear in train AND in test_seen_brands (with strictly unseen raw_text).
FLAGSHIP_TIER1_BRANDS: Dict[str, Dict[str, List[str]]] = {
    "food_groceries": {
        "IT": [
            "Esselunga", "Conad", "Conad Superstore", "Conad City", "Coop", "Ipercoop",
            "Lidl", "Lidl Italia", "Carrefour", "Carrefour Market", "Carrefour Express",
            "Eurospin", "Pam Panorama", "Penny Market", "Despar", "MD Discount",
            "Bennet", "Tigros", "Famila", "Iper La Grande I", "NaturaSì", "Todis",
            "Crai", "Eataly", "U2 Supermercato", "Sigma", "Aldi",
        ],
        "EU": [
            "Hofer", "Aldi Sud", "Aldi Nord", "Rewe", "Edeka", "Kaufland",
            "Monoprix", "Auchan", "E.Leclerc", "Intermarché", "Mercadona",
            "Albert Heijn", "Jumbo", "Waitrose", "Tesco", "Sainsbury's",
            "Spar", "Billa", "Delhaize", "Migros",
        ],
    },
    "food_restaurants": {
        "IT": [
            "Rossopomodoro", "Old Wild West", "Roadhouse Restaurant", "La Piadineria",
            "Signorvino", "Da Michele Pizzeria", "Sorbillo", "Fratelli La Bufala",
            "Temakinho", "Doppio Malto", "Pizzeria Spontini", "Miscusi",
            "Trattoria Da Gigi", "Osteria Del Borgo", "Trattoria Da Paolino",
            "Poke House", "Berberè Pizzeria", "Panino Giusto", "Pescaria",
        ],
        "EU": [
            "Vapiano", "L'Osteria", "Nando's", "Dishoom", "Hard Rock Cafe",
            "Wagamama", "Big Mamma", "Honest Burgers", "PizzaExpress",
            "Block House", "La Tagliatella", "Hans im Glück",
        ],
    },
    "food_bars_cafes": {
        "IT": [
            "Autogrill", "Chef Express", "McDonald's", "Burger King", "KFC",
            "Starbucks", "Illy Caffè", "Caffè Lavazza", "Venchi", "Grom",
            "Panino Giusto", "12 Oz Coffee", "Bar Centrale", "Pasticceria Marchesi",
            "Alice Pizza", "Caffè Vergnano", "Bar Sport", "Bar Stazione",
        ],
        "EU": [
            "Pret A Manger", "Costa Coffee", "Paul Bakery", "Le Pain Quotidien",
            "Joe & The Juice", "Dunkin'", "Subway", "Caffè Nero", "Greggs",
            "Backwerk", "Nordsee", "Five Guys", "Monkeys Cafe Bar", "Balthasar Kaffee Bar",
        ],
    },
    "food_delivery": {
        "IT": [
            "Deliveroo", "Deliveroo Italia", "Just Eat", "Just Eat Italy",
            "Glovo", "Glovo Italia", "Uber Eats", "Too Good To Go",
            "Cortilia", "Everli", "Esselunga a Casa", "Carrefour Now Delivery",
            "Alfonsino", "Winelivery", "MyMenu",
        ],
        "EU": [
            "Deliveroo", "Just Eat Takeaway", "Glovo", "Wolt", "Bolt Food",
            "Lieferando", "Thuisbezorgd.nl", "UberEats", "Flink", "HelloFresh",
        ],
    },
    "home_rent_mortgage": {
        "IT": [
            "Locazione Residenziale", "Canone Affitto Mensile", "Canone di Locazione",
            "Mutuo Casa Intesa", "Mutuo UniCredit", "Mutuo BPER Banca",
            "Mutuo Banco BPM", "Mutuo ING Arancio", "Mutuo Fineco", "DoveVivo",
            "Joivy Coliving", "Affitto Appartamento",
        ],
        "EU": [
            "Spotahome", "HousingAnywhere", "Vonovia", "Deutsche Wohnen",
            "Nexity Location", "Habyt Coliving", "BNP Paribas Immobilier",
            "Uniplaces", "Nationwide Mortgage", "ING Hypotheek",
        ],
    },
    "home_energy_gas": {
        "IT": [
            "Enel Energia", "Servizio Elettrico Nazionale", "Eni Plenitude",
            "A2A Energia", "Edison Energia", "Iren Luce Gas", "NeN Energia",
            "Sorgenia", "Hera Comm", "Acea Energia", "Illumia",
            "Octopus Energy Italia", "Dolomiti Energia", "Pulsee Luce Gas",
        ],
        "EU": [
            "E.ON Energie", "Vattenfall", "Engie", "EDF", "Iberdrola",
            "Endesa", "TotalEnergies", "Naturgy", "Octopus Energy",
            "Tibber", "British Gas", "Wien Energie",
        ],
    },
    "home_water_waste": {
        "IT": [
            "MM Servizio Idrico", "CAP Holding", "Acquedotto Pugliese", "Acea Ato 2",
            "Veritas Venezia", "Gruppo Hera Acqua", "SMAT Torino", "Iren Ambiente",
            "Publiacqua Firenze", "Gori Acqua", "Alia Servizi Ambientali",
            "AMA Roma TARI", "AMSA Milano Rifiuti", "TARI Tassa Rifiuti",
        ],
        "EU": [
            "Veolia Eau", "Suez Eau", "Berliner Wasserbetriebe", "Waternet Amsterdam",
            "Canal de Isabel II", "Thames Water", "Hamburg Wasser", "Aigües de Barcelona",
        ],
    },
    "home_internet_phone": {
        "IT": [
            "TIM", "Telecom Italia", "Vodafone Italia", "WindTre", "Fastweb",
            "Fastweb Casa", "Iliad", "Iliad Italia", "ho. Mobile", "Very Mobile",
            "Kena Mobile", "PosteMobile", "Eolo", "Sky Wifi", "Aruba Fibra",
            "Tiscali", "CoopVoce",
        ],
        "EU": [
            "Deutsche Telekom", "Orange", "SFR", "Bouygues Telecom", "O2",
            "Movistar", "KPN", "Proximus", "Swisscom", "A1 Telekom",
            "Vodafone", "Free Mobile", "Digi", "BT",
        ],
    },
    "home_maintenance_diy": {
        "IT": [
            "Leroy Merlin", "Tecnomat", "OBI", "Bricocenter", "Bricofer",
            "Brico io", "Self Italia", "Ferramenta Moderna", "Idraulica Pronto Intervento",
            "Elettricista Assistenza", "Manutenzione Caldaia",
        ],
        "EU": [
            "Hornbach", "Bauhaus", "Castorama", "Brico Dépôt", "B&Q",
            "Screwfix", "Toom Baumarkt", "Praxis", "Gamma", "Mr. Bricolage",
        ],
    },
    "home_condo_fees": {
        "IT": [
            "Spese Condominiali", "Rata Condominio", "Amministrazione Condominio",
            "Studio Amministrazioni Stabili", "Quota Ordinaria Condominio",
            "Condominio Residenziale", "Gestione Condominiale", "Supercondominio",
        ],
        "EU": [
            "Foncia Copropriété", "Citya Immobilier Syndic", "Hausverwaltung",
            "WEG Hausgeld", "Nexity Syndic", "VvE Beheer", "Administración de Fincas",
        ],
    },
    "transport_fuel_ev": {
        "IT": [
            "Eni", "Eni Station", "Enilive", "Agip Eni", "Q8", "Q8 Easy",
            "IP", "API-IP", "Tamoil", "Esso", "Beyfin", "TotalErg",
            "Enel X Way", "Be Charge", "Ionity", "Tesla Supercharger",
            "Conad Self 24h", "Carrefour Carburanti", "Ewiva",
        ],
        "EU": [
            "Shell", "BP", "Aral", "TotalEnergies", "Circle K", "Repsol",
            "Cepsa", "OMV", "JET", "Orlen", "Fastned", "Allego", "EnBW mobility+",
        ],
    },
    "transport_public_transit": {
        "IT": [
            "Trenitalia", "Frecciarossa", "Italo NTV", "ATM Milano", "ATAC Roma",
            "Trenord", "GTT Torino", "Gruppo Torinese Trasporti", "TPER Bologna",
            "ANM Napoli", "ACTV Venezia", "Autolinee Toscane", "FlixBus", "Malpensa Express",
        ],
        "EU": [
            "Deutsche Bahn", "SNCF", "RATP", "Renfe", "NS Nederlandse Spoorwegen",
            "Eurostar", "SBB CFF FFS", "ÖBB", "BVG Berlin", "Transport for London",
            "TfL Oyster", "STIB", "TMB Barcelona", "Trainline", "Salzburg Verkehr",
        ],
    },
    "transport_toll_parking": {
        "IT": [
            "Telepass", "UnipolMove", "MooneyGo", "EasyPark", "Autostrade per l'Italia",
            "Milano Serravalle", "Saba Parcheggi", "APCOA Parking", "Quick Parking",
            "ParkinGO", "Parcheggio Aeroporto", "Strisce Blu",
        ],
        "EU": [
            "ASFINAG", "Vinci Autoroutes", "APRR", "Bip&Go", "Via Verde",
            "Q-Park", "Indigo Park", "RingGo", "PayByPhone", "Parkgarage",
        ],
    },
    "transport_ride_sharing": {
        "IT": [
            "Uber", "Uber Trip", "FreeNow", "itTaxi", "Wetaxi", "AppTaxi",
            "Lime", "Dott", "Bird", "Voi", "Cooltra", "Enjoy Eni", "Share Now",
        ],
        "EU": [
            "Uber", "Bolt", "Cabify", "FreeNow", "Sixt Share",
            "Miles Mobility", "Tier", "Lime", "Voi", "G7 Taxi", "Addison Lee",
        ],
    },
    "transport_vehicle_insurance_tax": {
        "IT": [
            "Prima Assicurazioni", "UnipolSai Auto", "Allianz Direct", "Genertel",
            "Linear Assicurazioni", "Verti Assicurazioni", "ConTe.it",
            "Bollo Auto ACI", "Carglass", "Norauto", "Midas Italia", "Revisione Auto Dekra",
        ],
        "EU": [
            "ADAC", "HUK-COBURG", "Allianz Autoversicherung", "AXA France Auto",
            "Admiral Insurance", "Mapfre Autos", "Línea Directa", "TÜV Rheinland",
            "Kwik Fit", "Carglass",
        ],
    },
    "shopping_clothing_shoes": {
        "IT": [
            "OVS", "Calzedonia", "Intimissimi", "Tezenis", "Benetton", "Geox",
            "Bata", "Scarpe&Scarpe", "PittaRosso", "Goldenpoint", "Zara",
            "H&M", "Mango", "Zalando", "Vinted", "Bershka", "Pull&Bear",
            "Stradivarius", "Massimo Dutti", "Foot Locker", "Boggi Milano",
        ],
        "EU": [
            "ASOS", "Uniqlo", "Primark", "COS", "& Other Stories", "C&A",
            "JD Sports", "About You", "Shein", "Kiabi", "Deichmann", "Next",
        ],
    },
    "shopping_electronics": {
        "IT": [
            "MediaWorld", "Unieuro", "Euronics", "Expert", "Trony", "Comet",
            "Apple Store", "R-Store", "Samsung Experience Store", "Dyson Demo Store",
            "Refurbed", "Swappie", "BPM Power",
        ],
        "EU": [
            "MediaMarkt", "Saturn", "Fnac", "Darty", "Currys", "Coolblue",
            "Cyberport", "Alternate", "LDLC", "Boulanger", "Google Store",
            "Microsoft Store", "Logitech", "PCComponentes",
        ],
    },
    "shopping_home_furniture": {
        "IT": [
            "IKEA", "Mondo Convenienza", "Chateau d'Ax", "Poltronesofà",
            "Conforama", "Coin Casa", "Bassetti", "Caleffi", "Zara Home",
            "H&M Home", "Mango Home", "Maisons du Monde", "Kasanova", "Thun Casa",
        ],
        "EU": [
            "IKEA", "JYSK", "Westwing", "Sklum", "XXXLutz", "Habitat",
            "Maisons du Monde", "Muji", "Søstrene Grene", "Flying Tiger Copenhagen",
            "Dunelm", "Wayfair",
        ],
    },
    "shopping_general_marketplace": {
        "IT": [
            "Amazon", "Amazon.it", "Amzn Mktp", "Amazon Marketplace",
            "eBay", "Subito.it", "Wallapop", "AliExpress", "Temu",
            "La Rinascente", "UPIM", "Coin", "Action", "Pepco", "Privalia", "Zalando Privé",
        ],
        "EU": [
            "Amazon EU", "Amazon DE", "Amazon UK", "Amazon FR", "El Corte Inglés",
            "Galeries Lafayette", "Harrods", "John Lewis", "Bol.com", "Cdiscount",
            "Rakuten", "Otto.de", "Etsy", "Allegro", "Digitec Galaxus",
        ],
    },
    "health_pharmacy": {
        "IT": [
            "Farmacia Comunale", "LloydsFarmacia", "Benu Farmacia", "Dr. Max Farmacia",
            "Redcare", "Farmaè", "1000Farmacie", "eFarma", "Farmasave",
            "Parafarmacia Conad", "Parafarmacia Coop", "Parafarmacia Esselunga",
            "Farmacia San Carlo", "Farmacia Centrale",
        ],
        "EU": [
            "DocMorris", "Shop Apotheke", "Boots Pharmacy", "dm-drogerie markt",
            "Rossmann", "Kruidvat", "Newpharma", "Atida", "Promofarma",
            "Apotheke am Bahnhof", "Pharmacie Lafayette",
        ],
    },
    "health_medical_visits": {
        "IT": [
            "Centro Medico Santagostino", "Synlab Italia", "Humanitas", "Bianalisi",
            "CDI Centro Diagnostico", "Auxologico", "Ospedale San Raffaele",
            "Cerba HealthCare", "Lifebrain", "MioDottore", "Unobravo", "Serenis",
            "Poliambulatorio Medico", "ASL Ticket Visita",
        ],
        "EU": [
            "Doctolib", "Kry", "Livi", "Bupa", "Quirónsalud", "Helios Kliniken",
            "Asklepios", "Ramsay Santé", "Medicover", "Synlab", "Sanitas",
        ],
    },
    "health_dentist_optics": {
        "IT": [
            "DentalPro", "Bludental", "Primo Caredent", "Vitaldent",
            "Salmoiraghi & Viganò", "GrandVision", "Lama Optical", "Nau!",
            "Ottica Avanzi", "VisionOttica", "Fielmann Italia", "Studio Dentistico",
        ],
        "EU": [
            "Specsavers", "Apollo-Optik", "Fielmann", "Mister Spex", "Ace & Tate",
            "Jimmy Fairly", "Pearle Opticiens", "Alain Afflelou", "Krys",
            "Bupa Dental", "Colosseum Dental",
        ],
    },
    "health_personal_grooming": {
        "IT": [
            "Sephora", "Douglas", "Pinalli", "Ethos Profumerie", "KIKO Milano",
            "Wycon Cosmetics", "Lush", "L'Occitane", "Jean Louis David",
            "Aldo Coppola", "Tigotà", "Acqua & Sapone", "Marionnaud", "Barber Shop",
        ],
        "EU": [
            "Sephora", "Douglas", "Rituals", "Kiehl's", "Yves Rocher",
            "The Body Shop", "Nocibé", "Lookfantastic", "Notino", "Treatwell",
            "Franck Provost", "Toni & Guy", "MAC Cosmetics",
        ],
    },
    "leisure_streaming_subscriptions": {
        "IT": [
            "Netflix", "Spotify", "Spotify AB", "Disney+", "Amazon Prime",
            "Amazon Prime Video", "YouTube Premium", "Now TV", "DAZN",
            "TimVision", "Sky Go", "Apple.com/bill", "Google One", "Google *One",
            "Google *YouTube Premium", "Apple TV+", "Audible", "Storytel",
        ],
        "EU": [
            "Netflix", "Spotify AB", "Disney Plus", "YouTube Premium", "Twitch",
            "Crunchyroll", "Deezer", "Tidal", "Paramount+", "Canal+",
            "Apple TV+", "Audible", "Patreon", "Substack", "RTL+",
        ],
    },
    "leisure_cinema_theatre_events": {
        "IT": [
            "UCI Cinemas", "The Space Cinema", "TicketOne", "Vivaticket",
            "Ticketmaster Italia", "Dice.fm", "Teatro alla Scala", "Notorious Cinemas",
            "Anteo Palazzo del Cinema", "Fever Italia", "Teatro Sistina",
        ],
        "EU": [
            "Eventim", "Ticketmaster", "StubHub", "Pathé", "Odeon Cinemas",
            "Vue Cinemas", "Cineworld", "CinemaxX", "Kinepolis", "Yelmo Cines",
            "See Tickets", "Mozartkino",
        ],
    },
    "leisure_books_culture": {
        "IT": [
            "La Feltrinelli", "Mondadori Store", "Giunti al Punto", "Libraccio",
            "Hoepli", "IBS.it", "Corriere della Sera", "La Repubblica",
            "Il Sole 24 Ore", "Il Post", "Internazionale", "Readly", "Panini Comics",
        ],
        "EU": [
            "Waterstones", "Thalia", "Hugendubel", "Fnac Livres", "Casa del Libro",
            "Kindle Store", "Kobo Rakuten", "The Economist", "Financial Times",
            "The Guardian", "Le Monde", "El País", "Blinkist",
        ],
    },
    "leisure_gaming": {
        "IT": [
            "PlayStation Store", "Nintendo eShop", "Xbox Game Pass", "Steam",
            "GameStop Italia", "Instant Gaming", "Eneba", "Gamelife", "Epic Games",
            "Riot Games", "Blizzard", "Twitch Bits",
        ],
        "EU": [
            "Steam Valve", "PlayStation Network", "Nintendo Europe", "Xbox Live",
            "Epic Games", "Riot Games", "Battle.net", "Ubisoft", "EA Sports",
            "Roblox", "Supercell", "GOG.com", "Humble Bundle",
        ],
    },
    "sport_gym_memberships": {
        "IT": [
            "Virgin Active", "McFIT", "FitActive", "Anytime Fitness",
            "GetFit", "20Hours", "Tonic Fitness", "Playtomic", "Orange Palestre",
            "Piscina Comunale", "CrossFit Box",
        ],
        "EU": [
            "Basic-Fit", "PureGym", "The Gym Group", "David Lloyd", "John Reed Fitness",
            "Holmes Place", "Fitness First", "Urban Sports Club", "ClassPass",
            "Fitness Park", "FitX",
        ],
    },
    "sport_equipment_wear": {
        "IT": [
            "Decathlon", "Cisalfa Sport", "DF Sport Specialist", "Maxi Sport",
            "Nencini Sport", "Sportler", "Longoni Sport", "All4Cycling", "Mister Running",
        ],
        "EU": [
            "Decathlon", "Nike Store", "Adidas", "Puma", "Under Armour", "Asics",
            "Lululemon", "Gymshark", "Intersport", "Sports Direct", "Wiggle",
            "Canyon Bicycles", "Salomon", "Patagonia",
        ],
    },
    "sport_wellness_spa": {
        "IT": [
            "QC Terme", "Terme di Saturnia", "Aquardens Verona", "Terme di Sirmione",
            "Monticello SPA", "Asmana Wellness World", "Terme di Merano",
            "Lefay Resort & SPA", "Abano Terme Spa",
        ],
        "EU": [
            "Vabali Spa", "Therme Erding", "Therme Wien", "Széchenyi Baths",
            "Blue Lagoon", "Caldea Andorra", "Aire Ancient Baths", "Champneys",
        ],
    },
    "travel_flights": {
        "IT": [
            "ITA Airways", "Ryanair", "EasyJet", "Wizz Air", "Neos Air",
            "Volotea", "Vueling", "Air Dolomiti", "eDreams", "Lastminute.com", "Volagratis",
        ],
        "EU": [
            "Ryanair", "EasyJet", "Wizz Air", "Vueling", "Lufthansa", "Air France",
            "KLM", "British Airways", "Iberia", "Swiss", "Austrian Airlines",
            "TAP Air Portugal", "Transavia", "Eurowings", "SAS", "Aer Lingus",
        ],
    },
    "travel_lodging": {
        "IT": [
            "Booking.com", "Airbnb", "Expedia", "Hotels.com", "Starhotels",
            "UNAHOTELS", "NH Hotels Italia", "Best Western Italia",
            "B&B Hotels Italia", "Ostello Bello", "Agriturismo Italia",
        ],
        "EU": [
            "Booking.com", "Airbnb", "Expedia", "Hotels.com", "Marriott Bonvoy",
            "Hilton", "Accor Ibis", "Novotel", "Mercure", "Hostelworld",
            "Motel One", "Premier Inn", "CitizenM", "Meliá Hotels",
        ],
    },
    "travel_car_rental": {
        "IT": [
            "Sicily by Car", "Locauto Rent", "Maggiore", "Leasys Rent",
            "Drivalia", "Noleggiare", "Sixt", "Europcar", "Hertz", "Avis",
        ],
        "EU": [
            "Sixt", "Europcar", "Hertz", "Avis", "Budget", "Enterprise",
            "Alamo", "Goldcar", "Centauro", "Rentalcars.com", "DiscoverCars",
            "Indie Campers", "Roadsurfer",
        ],
    },
    "travel_attractions_tours": {
        "IT": [
            "GetYourGuide", "Tiqets", "Viator", "Musement", "Musei Vaticani",
            "Galleria degli Uffizi", "Parco Colosseo", "Gardaland", "Mirabilandia",
            "Acquario di Genova", "Museo Egizio Torino", "Pinacoteca di Brera",
        ],
        "EU": [
            "GetYourGuide", "Tiqets", "Viator", "Civitatis", "Klook",
            "Musée du Louvre", "Disneyland Paris", "Europa-Park", "Sagrada Família",
            "Rijksmuseum", "Van Gogh Museum", "London Eye", "Tower of London",
        ],
    },
    "family_education_school": {
        "IT": [
            "Università Bocconi", "Politecnico di Milano", "Sapienza Università di Roma",
            "Università di Bologna", "Retta Asilo Nido", "Mensa Scolastica",
            "Pago in Rete MIUR", "Autoscuola Scuola Guida", "Sitly Babysitter",
        ],
        "EU": [
            "ParentPay", "Lycée Français", "Goethe-Institut", "Alliance Française",
            "British Council", "Instituto Cervantes", "Kita Gebühren", "Bright Horizons",
        ],
    },
    "family_baby_toys": {
        "IT": [
            "Prénatal", "Chicco", "Toys Center", "Bimbostore", "Città del Sole",
            "Giochi Preziosi", "Original Marines", "Idexé", "Brums", "Peg Perego",
        ],
        "EU": [
            "LEGO Store", "Smyths Toys", "Hamleys", "Vertbaudet", "Okaïdi",
            "Petit Bateau", "Babymarkt.de", "Cybex", "Bugaboo", "Stokke", "Playmobil",
        ],
    },
    "family_pets_care": {
        "IT": [
            "Arcaplanet", "L'Isola dei Tesori", "Maxi Zoo Italia", "Bauzaar",
            "Zooplus", "Bitiba", "Clinica Veterinaria", "Ambulatorio Veterinario",
        ],
        "EU": [
            "Zooplus", "Fressnapf", "Pets at Home", "Bitiba", "Tiendanimal",
            "Kiwoko", "AniCura", "Maxi Zoo", "Tom&Co",
        ],
    },
    "financial_bank_fees": {
        "IT": [
            "Intesa Sanpaolo Canone", "Fineco Bank", "UniCredit Canone",
            "Commissione Carta Nexi", "Imposta di Bollo Conto Corrente",
            "Banca Mediolanum Canone", "Buddybank", "Hype Next", "Illimity",
            "Canone piano Premium", "Commissione Prelievo ATM", "American Express Quota",
        ],
        "EU": [
            "Revolut Metal", "Revolut Premium", "N26 You", "Wise Transfer Fee",
            "Bunq", "Curve Metal", "Monzo Plus", "Qonto", "Vivid Prime",
        ],
    },
    "financial_loans_installments": {
        "IT": [
            "Findomestic", "Findomestic Banca", "Agos Ducato", "Compass Banca",
            "Santander Consumer", "Cofidis", "Younited Credit", "Scalapay",
            "PagoDIL", "Klarna", "PayPal Paga in 3 Rate", "CA Auto Bank",
        ],
        "EU": [
            "Klarna", "PayPal Pay in 3", "Alma Pay", "Oney", "Cetelem",
            "Clearpay", "Afterpay", "Auxmoney", "Zopa", "Monzo Flex", "Targobank Kredit",
        ],
    },
    "financial_insurance_pension": {
        "IT": [
            "Generali Italia Vita", "UnipolSai Previdenza", "Allianz Italia Vita",
            "Poste Vita", "Intesa Sanpaolo Vita", "Fondo Cometa", "Fondo Fonte",
            "Moneyfarm Previdenza", "SecondaPensione Amundi", "Heymondo", "Europ Assistance",
        ],
        "EU": [
            "Allianz Leben", "AXA France", "Zurich Insurance", "Aviva",
            "Legal & General", "Aegon", "NN Group", "Swiss Life", "Mapfre Vida",
            "HDI Versicherung", "PensionBee",
        ],
    },
    "taxes_income_property": {
        "IT": [
            "Agenzia delle Entrate", "Modello F24", "F24 Semplificato",
            "Agenzia delle Entrate Riscossione", "IMU Imposta Municipale",
            "IRPEF Acconto Saldo", "INPS Contributi", "Cedolare Secca",
        ],
        "EU": [
            "Finanzamt", "Finanzamt Österreich", "HMRC", "Impôts.gouv.fr",
            "Agencia Tributaria", "Belastingdienst", "Skatteverket",
        ],
    },
    "taxes_fines_penalties": {
        "IT": [
            "Polizia Municipale", "Polizia Locale Verbale", "Polizia Stradale",
            "Comune Area C Multa", "Autovelox Prefettura", "Sanzione ZTL",
            "Verbale Codice della Strada",
        ],
        "EU": [
            "ANTAI Amendes.gouv.fr", "Bußgeldstelle", "Ordnungsamt", "DVLA Fine",
            "DGT Multas", "CJIB Verkeersboete", "TfL Penalty Charge",
        ],
    },
    "taxes_public_services": {
        "IT": [
            "PagoPA", "Poste Italiane Bollettino", "Marca da Bollo Telematica",
            "Ministero Interno CIE", "Questura Passaporto", "ACI Pratiche Auto",
            "CAF ACLI", "Studio Commercialista", "Taxfix Italia", "Fiscozen",
        ],
        "EU": [
            "Gov.uk Passport Office", "Bürgeramt Gebühren", "ANTS France Titres",
            "Post Office Public Services", "Taxfix", "WISO Steuer", "Guichet.lu",
        ],
    },
    "work_courses_training": {
        "IT": [
            "Preply", "Udemy", "Coursera", "Boolean Careers", "Start2Impact",
            "Epicode", "Polimi Graduate School", "24ORE Business School",
            "Talent Garden Academy", "Babbel", "Learnn", "Domestika",
        ],
        "EU": [
            "Udemy", "Coursera", "edX", "Pluralsight", "LinkedIn Learning",
            "MasterClass", "Skillshare", "Codecademy", "DataCamp", "Preply",
            "Le Wagon", "Ironhack", "Duolingo Super", "Brilliant.org",
        ],
    },
    "work_software_saas": {
        "IT": [
            "OpenAI *ChatGPT", "OpenAI", "Anthropic Claude", "GitHub", "GitHub Copilot",
            "Cursor AI", "Aruba Cloud", "Fatture in Cloud", "Register.it",
            "Google Workspace", "Microsoft 365", "Canva", "Figma", "Notion",
            "Vercel", "Cloudflare", "AWS Amazon Web Services", "TeamSystem",
        ],
        "EU": [
            "OpenAI", "Anthropic", "GitHub", "Notion Labs", "Figma", "Canva",
            "Adobe Creative Cloud", "Vercel", "Cloudflare", "AWS", "Linear",
            "Slack", "Zoom", "JetBrains", "1Password", "Hetzner", "OVHcloud",
            "Proton AG", "DeepL Pro", "Dropbox",
        ],
    },
    "work_office_coworking": {
        "IT": [
            "Talent Garden", "Regus", "Copernico", "Spaces", "WeWork",
            "Buffetti", "Lyreco Italia", "Mondoffice", "Mail Boxes Etc.",
            "DHL Express", "Poste Delivery Business",
        ],
        "EU": [
            "WeWork", "Regus", "Spaces", "Mindspace", "Lyreco", "Viking Direct",
            "Staples Europe", "Office Depot", "Ryman", "Moleskine", "DHL",
        ],
    },
    "gifts_personal": {
        "IT": [
            "Pandora", "Stroili Oro", "Bluespirit", "Morellato", "Swarovski",
            "Thun", "Interflora", "Colvin", "Smartbox", "Wonderbox", "Tiffany & Co.",
        ],
        "EU": [
            "Pandora", "Swarovski", "Tiffany & Co", "Bloom & Wild", "Interflora",
            "Moonpig", "Cartier", "Montblanc", "Tous", "Hotel Chocolat",
        ],
    },
    "gifts_charity_ngos": {
        "IT": [
            "Croce Rossa Italiana", "Fondazione AIRC", "Save the Children Italia",
            "Emergency ONG", "Fondazione Telethon", "Medici Senza Frontiere",
            "UNICEF Italia", "WWF Italia", "FAI Fondo Ambiente", "Banco Alimentare",
        ],
        "EU": [
            "Médecins Sans Frontières", "UNICEF", "WWF", "Greenpeace",
            "Amnesty International", "Oxfam", "GoFundMe", "Wikimedia Foundation",
            "British Red Cross", "Cancer Research UK",
        ],
    },
    "vices_tobacco": {
        "IT": [
            "Tabaccheria Centrale", "Tabaccheria", "Rivendita Tabacchi",
            "IQOS Store", "Puff Store", "Svapo Store", "SvapoWeb", "Kiwi Vapor",
        ],
        "EU": [
            "Tabak Trafik", "Tabac Presse", "Estanco Tabacos", "Vape Club",
            "IQOS Store", "Le Petit Vapoteur", "Kiosk Tabak",
        ],
    },
    "vices_lottery_betting": {
        "IT": [
            "Sisal", "Sisal Matchpoint", "Snai", "Lottomatica", "Eurobet",
            "GoldBet", "Planetwin365", "SuperEnalotto", "Gratta e Vinci", "PokerStars",
        ],
        "EU": [
            "Bet365", "Betfair", "Unibet", "William Hill", "Ladbrokes",
            "Paddy Power", "FDJ Française des Jeux", "Tipico", "Bwin", "Winamax",
        ],
    },
    "income_salary": {
        "IT": [
            "Accenture Italia S.p.A.", "Reply S.p.A.", "Leonardo S.p.A.",
            "Eni S.p.A. Dipendenti", "Pirelli & C. S.p.A.", "INPS Pensione",
            "NoiPA Stipendio", "Capgemini Italia", "Deloitte Consulting",
            "Bonifico Stipendio", "Emolumenti Mensili",
        ],
        "EU": [
            "SAP SE Payroll", "Siemens AG", "Google Ireland Ltd", "Meta Platforms Ireland",
            "Spotify AB Payroll", "ASML Netherlands", "Airbus Operations",
            "Deel Payroll", "Remote.com Payroll", "ACME CAPITAL AG",
        ],
    },
    "income_refunds_cashback": {
        "IT": [
            "Satispay Cashback", "Nexi IoSi Cashback", "Revolut Cashback",
            "Amzn Mktp", "Amazon.it", "Trenitalia Rimborso", "MediaWorld Reso",
            "Zalando Reso", "PayPal Rimborso", "BBVA Gran Cashback",
            "Trade Republic Saveback", "Storno Carta",
        ],
        "EU": [
            "PayPal Refund", "Stripe Refund", "Klarna Refund", "Booking.com Refund",
            "Airbnb Refund", "Ryanair Compensation", "Lufthansa Refund",
            "TopCashback", "Vivid Cashback", "Amazon EU Refund",
        ],
    },
    "income_resale_secondhand": {
        "IT": [
            "Vinted", "Vinted Wallet Payout", "Subito.it", "TuttoSubito",
            "Wallapop", "eBay Vendite", "Vestiaire Collective", "Depop",
            "Catawiki", "Swappie", "Back Market", "Mercatopoli",
        ],
        "EU": [
            "Vinted UAB", "Wallapop SL", "Vestiaire Collective", "eBay Managed Payments",
            "Catawiki BV", "Leboncoin Paiement", "Kleinanzeigen", "StockX Payout",
            "Back Market", "Depop Payments",
        ],
    },
}


# ---------------------------------------------------------------------------
# 4. Split-Disjoint Italian / EU Ragioni Sociali Pools
# ---------------------------------------------------------------------------

_ALL_IT_SURNAMES: List[str] = [
    "Rossi", "Russo", "Ferrari", "Esposito", "Bianchi", "Romano", "Colombo", "Ricci",
    "Marino", "Greco", "Bruno", "Gallo", "Conti", "De Luca", "Mancini", "Costa",
    "Giordano", "Rizzo", "Lombardi", "Moretti", "Barbieri", "Fontana", "Santoro",
    "Mariani", "Rinaldi", "Caruso", "Ferrara", "Galli", "Martini", "Leone", "Longo",
    "Gentile", "Martinelli", "Vitale", "Lombardo", "Serra", "Coppola", "De Santis",
    "D'Angelo", "Marchetti", "Parisi", "Villa", "Conte", "Ferraro", "Ferri", "Fabbri",
    "Bianco", "Marini", "Grasso", "Valentini", "Messina", "Sala", "De Angelis",
    "Gatti", "Pellegrini", "Palumbo", "Sanna", "Farina", "Rizzi", "Monti", "Cattaneo",
    "Morelli", "Amato", "Silvestri", "Mazza", "Testa", "Grassi", "Pellegrino",
    "Carbone", "Giuliani", "Benedetti", "Barone", "Rossetti", "Caputo", "Montanari",
    "Guerra", "Palmieri", "Bernardi", "Martino", "Fiore", "De Rosa", "Ferretti",
    "Bellini", "Basile", "Riva", "Donati", "Piras", "Vitali", "Battaglia", "Sartori",
    "Neri", "Costantini", "Milani", "Pagano", "Ruggiero", "Sorrentino", "D'Amico",
    "Orlando", "Damico", "Negri", "Napolitano", "Valenti", "Basso",
    "Clemente", "Guglielmi", "Perrone", "Migliore", "Berti", "Zanetti", "Castelli",
    "Venturi", "Cappelli", "Sabatini", "Giacomini", "Baldi", "Furlan", "Piazza",
    "Lucchesi", "Bettini", "Puglisi", "Toscano", "Bozzo", "Raimondi", "Cacciatore",
    "Zambon", "Bianchi-Moro", "Piccolo", "Guidi", "Monetti", "Cipriani", "Bellucci",
    "Sacchi", "Fornari", "Cavalli", "Moro", "Pini", "Rinaldi-Sarti", "Trevisan",
    "Visconti", "Alberti", "Bevilacqua", "Galli-Riva", "Fiorini", "Marchi", "Cozza",
    "Ventura", "Poli", "Grimaldi", "Bonetti", "Zappa",
]

_SEEN_SURNAMES: Set[str] = set()
_UNIQUE_SURNAMES: List[str] = []
for _s in _ALL_IT_SURNAMES:
    if _s.lower() not in _SEEN_SURNAMES:
        _SEEN_SURNAMES.add(_s.lower())
        _UNIQUE_SURNAMES.append(_s)

_N_SUR = len(_UNIQUE_SURNAMES)
_SUR_TRAIN_END = int(_N_SUR * 0.80)
_SUR_VAL_END = int(_N_SUR * 0.90)

SPLIT_SURNAMES: Dict[str, List[str]] = {
    "train": _UNIQUE_SURNAMES[:_SUR_TRAIN_END],
    "val": _UNIQUE_SURNAMES[_SUR_TRAIN_END:_SUR_VAL_END],
    "test": _UNIQUE_SURNAMES[_SUR_VAL_END:],
}

SPLIT_FIRST_NAMES: Dict[str, List[str]] = {
    "train": [
        "Marco", "Luca", "Andrea", "Matteo", "Francesco", "Alessandro", "Lorenzo",
        "Davide", "Simone", "Federico", "Elena", "Giulia", "Chiara", "Sara",
        "Francesca", "Laura", "Valentina", "Martina", "Silvia", "Paola",
    ],
    "val": ["Gabriele", "Riccardo", "Tommaso", "Beatrice", "Alice", "Federica"],
    "test": ["Filippo", "Edoardo", "Niccolo", "Camilla", "Giorgia", "Rebecca"],
}

SPLIT_EU_NAMES: Dict[str, List[str]] = {
    "train": [
        "Muller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner",
        "Becker", "Schulz", "Hoffmann", "Bernard", "Dubois", "Thomas", "Robert",
        "Garcia", "Rodriguez", "Lopez", "De Vries", "Van Dijk", "Bakker", "Jensen",
        "Lindqvist", "Kowalski", "Novak",
    ],
    "val": ["Krause", "Lefevre", "Sanchez", "Visser", "Hansen"],
    "test": ["Richter", "Moreau", "Fernandez", "Mulder", "Svensson"],
}


# ---------------------------------------------------------------------------
# 5. Merchant Normalization & 3-Tier Registry Loading
# ---------------------------------------------------------------------------

_LEGAL_SUFFIX_RE = re.compile(
    r"\b(s\.?p\.?a\.?|s\.?r\.?l\.?s?\.?|s\.?n\.?c\.?|s\.?a\.?s\.?|s\.?a\.?|"
    r"gmbh|ag|bv|nv|ltd|llc|inc|corp|plc|sarl|sas|sl|uab|ab|se|oy|as|italia|italy|eu)\b",
    re.IGNORECASE,
)

_MIMIT_CORP_RE = re.compile(
    r"\b(s\.?r\.?l\.?s?\.?|s\.?p\.?a\.?|s\.?n\.?c\.?|s\.?a\.?s\.?|ditta|"
    r"stazione\s+di\s+servizio|impianto|carburanti\s+di|f\.lli|fratelli|figli|"
    r"autotrasporti|sas\s+di|snc\s+di|srl)\b",
    re.IGNORECASE,
)


def normalize_merchant_key(name: str) -> str:
    """Canonicalize merchant name for deduplication and leak-free split assignment."""
    txt = name.lower().strip()
    txt = txt.replace("&", " ")
    txt = _LEGAL_SUFFIX_RE.sub(" ", txt)
    txt = re.sub(r"[^a-z0-9]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _load_curated_from_scraper() -> Optional[Dict[str, Dict[str, List[str]]]]:
    scraper_path = Path(__file__).resolve().parent / "01_scrape_open_data.py"
    if not scraper_path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location("_scrape_open_data_ref", scraper_path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cat = getattr(mod, "CURATED_CATALOG", None)
        return cat if isinstance(cat, dict) else None
    except Exception:
        return None


def _build_local_ragioni_sociali(micro_cat: str, scope: str, split: str) -> List[str]:
    """Deterministically generate split-isolated local counterparties across all 53 categories."""
    surnames = SPLIT_SURNAMES[split] if scope == "IT" else SPLIT_EU_NAMES[split]
    firsts = SPLIT_FIRST_NAMES[split]
    out: List[str] = []

    if scope == "IT":
        it_templates: Dict[str, List[str]] = {
            "food_groceries": [
                "ALIMENTARI {S} S.N.C.", "MACELLERIA {S} {F}", "PANIFICIO PASTICCERIA {S} S.A.S."
            ],
            "food_restaurants": [
                "TRATTORIA DA {F} DI {S} S.N.C.", "PIZZERIA {S} S.R.L.", "OSTERIA {S} S.A.S."
            ],
            "food_bars_cafes": [
                "BAR {S} S.A.S.", "CAFFETTERIA {S} {F} S.N.C.", "PASTICCERIA {S} S.R.L."
            ],
            "food_delivery": [
                "DELIVERY EXPRESS {S}", "FOOD COURIER {S} S.R.L.", "ORDINE CIBO DOMICILIO {S}"
            ],
            "home_rent_mortgage": [
                "IMMOBILIARE {S} S.R.L.", "LOCAZIONE {S} {F}", "AFFITTO CASA {S} {F}"
            ],
            "home_energy_gas": [
                "{S} ENERGIA LUCE GAS S.R.L.", "FORNITURA GAS METANO {S}"
            ],
            "home_water_waste": [
                "CONSORZIO IDRICO {S}", "SERVIZIO RIFIUTI TARI {S}"
            ],
            "home_internet_phone": [
                "{S} FIBRA TELECOM S.R.L.", "TELEFONIA MOBILE {S}"
            ],
            "home_maintenance_diy": [
                "FERRAMENTA {S} S.N.C.", "IDRAULICA {S} {F} S.N.C.", "IMPIANTI ELETTRICI {S} S.R.L."
            ],
            "home_condo_fees": [
                "AMMINISTRAZIONI {S} S.R.L.", "CONDOMINIO VIA {S} 14"
            ],
            "transport_fuel_ev": [
                "AREA SERVIZIO CARBURANTI {S} S.N.C.", "RICARICA EV {S}"
            ],
            "transport_public_transit": [
                "AUTOLINEE {S} S.R.L.", "TRASPORTI REGIONALI {S}"
            ],
            "transport_toll_parking": [
                "AUTORIMESSA PARCHEGGIO {S} S.R.L.", "GARAGE SOSTA {S}"
            ],
            "transport_ride_sharing": [
                "TAXI CONSORZIO {S}", "NCC AUTONOLEGGIO CONDUCENTE {S}"
            ],
            "transport_vehicle_insurance_tax": [
                "AGENZIA ASSICURAZIONI AUTO {S} S.N.C.", "OFFICINA REVISIONE AUTO {S}"
            ],
            "shopping_clothing_shoes": [
                "BOUTIQUE ABBIGLIAMENTO {S}", "CALZATURE PELLETTERIA {S} S.N.C."
            ],
            "shopping_electronics": [
                "ELETTRONICA HI-FI {S} S.R.L.", "INFORMATICA COMPUTER {S}"
            ],
            "shopping_home_furniture": [
                "MOBILIFICIO ARREDAMENTO {S} S.R.L.", "TESSILE CASA {S}"
            ],
            "shopping_general_marketplace": [
                "EMPORIO STORE {S} S.R.L.", "BAZAR CASA {S}"
            ],
            "health_pharmacy": [
                "FARMACIA DOTT. {S} S.N.C.", "FARMACIA {S} S.R.L."
            ],
            "health_medical_visits": [
                "STUDIO MEDICO DOTT. {S}", "POLIAMBULATORIO {S} S.R.L."
            ],
            "health_dentist_optics": [
                "STUDIO DENTISTICO DR. {S}", "OTTICA {S} S.N.C."
            ],
            "health_personal_grooming": [
                "SALONE {F} & {S} S.A.S.", "CENTRO ESTETICO {S} S.R.L."
            ],
            "leisure_streaming_subscriptions": [
                "PIATTAFORMA STREAMING {S} PLUS", "ABBONAMENTO MUSICA VIDEO {S}"
            ],
            "leisure_cinema_theatre_events": [
                "MULTISALA CINEMA {S}", "TEATRO STABILE {S}"
            ],
            "leisure_books_culture": [
                "LIBRERIA {S} S.N.C.", "EDICOLA CARTOLIBRERIA {S}"
            ],
            "leisure_gaming": [
                "GAMING STORE {S}", "VIDEOGAME SHOP {S} S.N.C."
            ],
            "sport_gym_memberships": [
                "PALESTRA FITNESS CLUB {S}", "CENTRO NUOTO SPORTIVO {S}"
            ],
            "sport_equipment_wear": [
                "ARTICOLI SPORTIVI {S} S.R.L.", "CICLI SPORT {S}"
            ],
            "sport_wellness_spa": [
                "CENTRO BENESSERE SPA {S}", "TERME MASSAGGI {S}"
            ],
            "travel_flights": [
                "COMPAGNIA AEREA {S} AIRLINES", "VOLI CHARTER {S} AIR"
            ],
            "travel_lodging": [
                "HOTEL ALBERGO {S}", "B&B RESIDENCE {S}"
            ],
            "travel_car_rental": [
                "AUTONOLEGGIO RENT A CAR {S} S.R.L.", "NOLEGGIO FURGONI {S}"
            ],
            "travel_attractions_tours": [
                "MUSEO CIVICO {S}", "AGENZIA ESCURSIONI TOUR {S}"
            ],
            "family_education_school": [
                "ISTITUTO SCOLASTICO {S}", "SCUOLA MATERNA {S}"
            ],
            "family_baby_toys": [
                "GIOCATTOLI INFANZIA {S} S.N.C.", "MODA BIMBI {S}"
            ],
            "family_pets_care": [
                "AMBULATORIO VETERINARIO DR. {S}", "CLINICA VETERINARIA {S} S.R.L."
            ],
            "financial_bank_fees": [
                "CANONE CONTO BANCA {S}", "COMMISSIONI BANCARIE {S}"
            ],
            "financial_loans_installments": [
                "FINANZIARIA CREDITO {S} S.P.A.", "PRESTITO RATEALE {S}"
            ],
            "financial_insurance_pension": [
                "FONDO PREVIDENZA {S}", "ASSICURAZIONE VITA {S}"
            ],
            "taxes_income_property": [
                "F24 TRIBUTI {S}", "IMPOSTA MUNICIPALE COMUNE DI {S}"
            ],
            "taxes_fines_penalties": [
                "COMANDO POLIZIA LOCALE {S}", "VERBALE SANZIONE {S}"
            ],
            "taxes_public_services": [
                "SPORTELLO COMUNALE {S}", "STUDIO COMMERCIALISTA {S}", "CAF E SERVIZI {S} S.R.L."
            ],
            "work_courses_training": [
                "ACCADEMIA CORSI FORMAZIONE {S}", "MASTER CERTIFICAZIONE {S}"
            ],
            "work_software_saas": [
                "{S} CLOUD SOFTWARE SAAS", "DOMINI HOSTING {S} TECH"
            ],
            "work_office_coworking": [
                "COWORKING {S} S.R.L.", "CARTOLERIA UFFICIO {S} S.N.C."
            ],
            "gifts_personal": [
                "GIOIELLERIA {S} S.N.C.", "FIORERIA FIORISTA {S}"
            ],
            "gifts_charity_ngos": [
                "FONDAZIONE ONLUS {S}", "ASSOCIAZIONE BENEFICA {S}"
            ],
            "vices_tobacco": [
                "TABACCHERIA {S} N.12", "RIVENDITA TABACCHI {S}"
            ],
            "vices_lottery_betting": [
                "SCOMMESSE SPORTIVE {S}", "RICEVITORIA LOTTO {S}"
            ],
            "income_salary": [
                "{S} SISTEMI S.R.L.", "GRUPPO {S} S.P.A.", "STUDIO ASSOCIATO {S}"
            ],
            "income_refunds_cashback": [
                "RIMBORSO RESO MERCE {S}", "CASHBACK CARTA {S}"
            ],
            "income_resale_secondhand": [
                "VENDITA USATO PIATTAFORMA {S}", "PAYOUT SECONDHAND {S}"
            ],
        }
        tpls = it_templates.get(micro_cat, ["ESERCENTE {S} S.R.L."])
        for i, sur in enumerate(surnames[:10]):
            fn = firsts[i % len(firsts)]
            tpl = tpls[i % len(tpls)]
            out.append(tpl.format(S=sur.upper(), F=fn.upper()))
    else:
        eu_templates: Dict[str, List[str]] = {
            "food_groceries": ["SUPERMARKT {S} GMBH", "EPICERIE {S} SARL"],
            "food_restaurants": ["BISTRO {S} GMBH", "RESTAURANT {S}"],
            "food_bars_cafes": ["CAFE {S} SARL", "{S} KAFFEE BAR"],
            "food_delivery": ["FOOD DELIVERY {S} GMBH", "MEAL EXPRESS {S}"],
            "home_rent_mortgage": ["IMMOBILIEN {S} GMBH", "MIETE {F} {S}"],
            "home_energy_gas": ["STADTWERKE ENERGIE {S}", "{S} POWER GAS"],
            "home_water_waste": ["WASSERWERK {S}", "WATER UTILITY {S}"],
            "home_internet_phone": ["{S} TELEKOM GMBH", "{S} MOBILE EU"],
            "home_maintenance_diy": ["BAUMARKT {S} GMBH", "HARDWARE DIY {S}"],
            "home_condo_fees": ["HAUSVERWALTUNG {S} GMBH", "SYNDIC {S}"],
            "transport_fuel_ev": ["TANKSTELLE {S} GMBH", "EV CHARGING {S}"],
            "transport_public_transit": ["VERKEHRSBETRIEBE {S}", "RAIL TRANSIT {S}"],
            "transport_toll_parking": ["PARKGARAGE {S}", "PARKPLATZ {S}"],
            "transport_ride_sharing": ["TAXI {S} GMBH", "RIDESHARE {S}"],
            "transport_vehicle_insurance_tax": ["KFZ VERSICHERUNG {S}", "CAR GARAGE {S}"],
            "shopping_clothing_shoes": ["FASHION MODE {S} GMBH", "SHOES APPAREL {S}"],
            "shopping_electronics": ["ELEKTRONIK {S} GMBH", "TECH HARDWARE {S}"],
            "shopping_home_furniture": ["MOEBEL HAUS {S}", "HOME DECOR {S}"],
            "shopping_general_marketplace": ["KAUFHAUS {S} GMBH", "ONLINE MARKET {S}"],
            "health_pharmacy": ["APOTHEKE {S}", "PHARMACIE {S}"],
            "health_medical_visits": ["PRAXIS DR. {S}", "MEDICAL CLINIC {S}"],
            "health_dentist_optics": ["ZAHNARZT DR. {S}", "OPTIK {S}"],
            "health_personal_grooming": ["COIFFEUR SALON {S}", "BEAUTY CARE {S}"],
            "leisure_streaming_subscriptions": ["STREAMING MEDIA {S}", "MUSIC TV PASS {S}"],
            "leisure_cinema_theatre_events": ["{S}KINO", "CONCERT TICKETS {S}"],
            "leisure_books_culture": ["BUCHHANDLUNG {S}", "BOOKSHOP {S}"],
            "leisure_gaming": ["GAMES STORE {S}", "ESPORTS PASS {S}"],
            "sport_gym_memberships": ["MYGYM {S}", "FITNESS STUDIO {S}"],
            "sport_equipment_wear": ["SPORT SHOP {S}", "OUTDOOR GEAR {S}"],
            "sport_wellness_spa": ["THERME SPA {S}", "WELLNESS RESORT {S}"],
            "travel_flights": ["{S} AIRWAYS", "FLY {S} AIRLINES"],
            "travel_lodging": ["HOTEL {S}", "{S} GUESTHOUSE"],
            "travel_car_rental": ["AUTOVERMIETUNG {S} GMBH", "RENT CAR {S}"],
            "travel_attractions_tours": ["MUSEUM {S}", "CITY TOURS {S}"],
            "family_education_school": ["AKADEMIE SCHULE {S}", "KINDER SCHULE {S}"],
            "family_baby_toys": ["SPIELWAREN {S} GMBH", "BABY TOYS {S}"],
            "family_pets_care": ["TIERARZT {S}", "PET CARE CLINIC {S}"],
            "financial_bank_fees": ["BANK ACCOUNT FEE {S}", "CARD PLAN {S}"],
            "financial_loans_installments": ["KREDIT BANK {S} AG", "FINANCE LOAN {S}"],
            "financial_insurance_pension": ["VERSICHERUNG {S} AG", "PENSION FUND {S}"],
            "taxes_income_property": ["FINANZAMT STEUER {S}", "TAX OFFICE {S}"],
            "taxes_fines_penalties": ["BUSSGELDSTELLE {S}", "TRAFFIC FINE {S}"],
            "taxes_public_services": ["BUERGERAMT {S}", "MUNICIPAL FEE {S}"],
            "work_courses_training": ["TRAINING ACADEMY {S}", "CERTIFICATION COURSE {S}"],
            "work_software_saas": ["{S} CLOUD SAAS", "DEV TOOLS {S} GMBH"],
            "work_office_coworking": ["COWORKING HUB {S}", "OFFICE SUPPLY {S}"],
            "gifts_personal": ["JUWELIER {S} GMBH", "FLOWERS GIFT {S}"],
            "gifts_charity_ngos": ["CHARITY FOUNDATION {S}", "NGO RELIEF {S}"],
            "vices_tobacco": ["TABAK TRAFIK {S}", "VAPE SHOP {S}"],
            "vices_lottery_betting": ["SPORTWETTEN {S}", "LOTTERY BET {S}"],
            "income_salary": ["{S} TECH GMBH", "{S} ENGINEERING AG"],
            "income_refunds_cashback": ["REFUND ORDER {S}", "CASHBACK CREDIT {S}"],
            "income_resale_secondhand": ["SECONDHAND PAYOUT {S}", "RESALE TRANSFER {S}"],
        }
        tpls = eu_templates.get(micro_cat, ["COMPANY {S} GMBH"])
        for i, sur in enumerate(surnames[:4]):
            fn = firsts[i % len(firsts)]
            tpl = tpls[i % len(tpls)]
            out.append(tpl.format(S=sur.upper(), F=fn.upper()))

    return out


# ---------------------------------------------------------------------------
# 6. Loading External Sources & Building Tiered Leak-Free Pools
# ---------------------------------------------------------------------------

def load_locations(locations_path: Path) -> List[Dict[str, str]]:
    """Load Italian municipalities and province abbreviations from JSON or fallback."""
    if not locations_path.exists():
        print(
            f"[WARNING] '{locations_path}' non trovato. Uso fallback ({len(FALLBACK_LOCATIONS)} comuni).",
            file=sys.stderr,
        )
        return list(FALLBACK_LOCATIONS)

    try:
        raw = json.loads(locations_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARNING] Errore lettura '{locations_path}' ({exc}). Uso fallback.", file=sys.stderr)
        return list(FALLBACK_LOCATIONS)

    items = raw.get("locations") or raw.get("comuni") or raw.get("data") or [] if isinstance(raw, dict) else raw
    parsed: List[Dict[str, str]] = []
    if isinstance(items, list):
        for entry in items:
            if not isinstance(entry, dict):
                continue
            comune = str(entry.get("comune") or entry.get("nome") or entry.get("city") or "").strip()
            prov = str(entry.get("provincia") or entry.get("sigla") or entry.get("prov") or "").strip().upper()
            if comune:
                parsed.append({"comune": comune, "provincia": prov[:2] if prov else "IT"})

    return parsed or list(FALLBACK_LOCATIONS)


def _extract_merchant_name(entry: object) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        return str(entry.get("name") or entry.get("merchant") or entry.get("brand") or "").strip()
    return ""


def load_merchants_registry(merchants_path: Path) -> Dict[str, Dict[str, List[str]]]:
    """Load merchant registry per (micro_cat, scope) merged with Flagship Tier-1 brands."""
    registry: Dict[str, Dict[str, List[str]]] = {
        micro: {"IT": list(FLAGSHIP_TIER1_BRANDS[micro]["IT"]), "EU": list(FLAGSHIP_TIER1_BRANDS[micro]["EU"])}
        for micro in ALL_MICROS
    }
    if not merchants_path.exists():
        print(
            f"[WARNING] '{merchants_path}' non trovato. Uso catalogo Tier-1 integrato.",
            file=sys.stderr,
        )
        return registry

    try:
        raw = json.loads(merchants_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARNING] Errore lettura '{merchants_path}' ({exc}). Uso catalogo Tier-1.", file=sys.stderr)
        return registry

    merchants_root = raw.get("merchants", raw) if isinstance(raw, dict) else {}
    for micro in ALL_MICROS:
        cat_data = merchants_root.get(micro, {}) if isinstance(merchants_root, dict) else {}
        if not isinstance(cat_data, dict):
            continue
        for scope in ("IT", "EU"):
            existing_norm = {normalize_merchant_key(m) for m in registry[micro][scope]}
            for entry in cat_data.get(scope, []):
                name = _extract_merchant_name(entry)
                if not name:
                    continue
                nk = normalize_merchant_key(name)
                if nk and nk not in existing_norm:
                    registry[micro][scope].append(name)
                    existing_norm.add(nk)

    return registry


def build_tiered_split_pools(
    registry: Dict[str, Dict[str, List[str]]],
    rng: random.Random,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Dict[str, Any]:
    """Partition merchants into Tier-1 (seen across splits) and strictly disjoint Tier-2/Tier-3.

    Returns:
      {
        "tier1": {micro: {"IT": [...], "EU": [...]}},
        "unseen": {micro: {split: {"IT": [...], "EU": [...]}}}
      }
    Guarantees zero normalized merchant overlap across train/val/test within `unseen`,
    and zero overlap between Tier-1 flagship keys and `unseen` keys.
    """
    curated_ref = _load_curated_from_scraper() or {}

    tier1_pools: Dict[str, Dict[str, List[str]]] = {
        m: {"IT": [], "EU": []} for m in ALL_MICROS
    }
    unseen_pools: Dict[str, Dict[str, Dict[str, List[str]]]] = {
        m: {"train": {"IT": [], "EU": []}, "val": {"IT": [], "EU": []}, "test": {"IT": [], "EU": []}}
        for m in ALL_MICROS
    }

    # Global key->split map prevents an identical entity appearing in different splits across categories
    global_unseen_split: Dict[str, str] = {}

    for micro in ALL_MICROS:
        flagship_keys_it = {normalize_merchant_key(x) for x in FLAGSHIP_TIER1_BRANDS[micro]["IT"]}
        flagship_keys_eu = {normalize_merchant_key(x) for x in FLAGSHIP_TIER1_BRANDS[micro]["EU"]}
        all_tier1_keys = flagship_keys_it | flagship_keys_eu

        # Curated tail (items in CURATED_CATALOG not in FLAGSHIP_TIER1_BRANDS) enrich Tier-2 unseen chains
        curated_tail_keys: Set[str] = set()
        for sc in ("IT", "EU"):
            for cname in curated_ref.get(micro, {}).get(sc, []):
                cnk = normalize_merchant_key(cname)
                if cnk and cnk not in all_tier1_keys:
                    curated_tail_keys.add(cnk)

        # Tier-1 list preserves flagship names
        for sc in ("IT", "EU"):
            tier1_pools[micro][sc] = list(FLAGSHIP_TIER1_BRANDS[micro][sc])

        # Group non-Tier-1 registry merchants by normalized key
        key_variants: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: {"IT": [], "EU": []})
        for sc in ("IT", "EU"):
            for name in registry[micro][sc]:
                nk = normalize_merchant_key(name)
                if not nk or nk in all_tier1_keys:
                    continue
                # Skip excessively long or noisy MIMIT corporate entries (> 45 chars or pure numbers)
                if len(name) > 48:
                    continue
                key_variants[nk][sc].append(name)

        # Cap MIMIT corporate operator pool in transport_fuel_ev so it stays proportional
        all_keys = list(key_variants.keys())
        if micro == "transport_fuel_ev":
            non_corp = [k for k in all_keys if not _MIMIT_CORP_RE.search(" ".join(key_variants[k]["IT"]))]
            corp = [k for k in all_keys if _MIMIT_CORP_RE.search(" ".join(key_variants[k]["IT"]))]
            rng.shuffle(corp)
            kept = set(non_corp + corp[:150])
            key_variants = {k: v for k, v in key_variants.items() if k in kept}

        preassigned: Dict[str, str] = {}
        unassigned_keys: List[str] = []
        for nk in key_variants:
            if nk in global_unseen_split:
                preassigned[nk] = global_unseen_split[nk]
            else:
                unassigned_keys.append(nk)

        rng.shuffle(unassigned_keys)
        n = len(unassigned_keys)
        if n == 1:
            preassigned[unassigned_keys[0]] = "train"
            global_unseen_split[unassigned_keys[0]] = "train"
        elif n == 2:
            preassigned[unassigned_keys[0]] = "train"
            preassigned[unassigned_keys[1]] = "test"
            global_unseen_split[unassigned_keys[0]] = "train"
            global_unseen_split[unassigned_keys[1]] = "test"
        elif n >= 3:
            # Allocate ~50% train, 25% val, 25% test on secondary Tier-2 chains so val_unseen and test_unseen stay rich
            n_val = max(1, round(n * 0.25))
            n_test = max(1, round(n * 0.25))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
            for k in unassigned_keys[:n_train]:
                preassigned[k] = "train"
                global_unseen_split[k] = "train"
            for k in unassigned_keys[n_train : n_train + n_val]:
                preassigned[k] = "val"
                global_unseen_split[k] = "val"
            for k in unassigned_keys[n_train + n_val :]:
                preassigned[k] = "test"
                global_unseen_split[k] = "test"

        for nk, sp in preassigned.items():
            for sc in ("IT", "EU"):
                if key_variants[nk][sc]:
                    unseen_pools[micro][sp][sc].append(key_variants[nk][sc][0])

        # Add split-disjoint Tier-3 Ragioni Sociali / counterparties (marked with tuple or tracked separately)
        for sp in ("train", "val", "test"):
            for sc in ("IT", "EU"):
                tier3_ents = _build_local_ragioni_sociali(micro, sc, sp)
                existing = {normalize_merchant_key(x) for x in unseen_pools[micro][sp][sc]} | all_tier1_keys
                for ent in tier3_ents:
                    nk = normalize_merchant_key(ent)
                    if nk and nk not in existing:
                        unseen_pools[micro][sp][sc].append(ent)
                        existing.add(nk)

        # Guarantee zero normalized key overlap across train/val/test inside unseen_pools
        seen_by_split: Dict[str, Set[str]] = {}
        for sp in ("train", "val", "test"):
            seen_by_split[sp] = {
                normalize_merchant_key(x)
                for sc in ("IT", "EU")
                for x in unseen_pools[micro][sp][sc]
            }
        for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = seen_by_split[s1] & seen_by_split[s2]
            if overlap:
                for sc in ("IT", "EU"):
                    unseen_pools[micro][s2][sc] = [
                        x for x in unseen_pools[micro][s2][sc]
                        if normalize_merchant_key(x) not in overlap
                    ]

    return {"tier1": tier1_pools, "unseen": unseen_pools}


# ---------------------------------------------------------------------------
# 7. Bank String Noise Augmentation, Bare Fintech Templates & Hard Negatives
# ---------------------------------------------------------------------------

_ACCENT_TRANS = str.maketrans("àèéìòùáéíóúäöüßçÀÈÉÌÒÙÁÉÍÓÚÄÖÜÇ", "aeeiouaeiouaouscAEEIOUAEIOUAOUC")

_MONTHS_IT = [
    "GENNAIO", "FEBBRAIO", "MARZO", "APRILE", "MAGGIO", "GIUGNO",
    "LUGLIO", "AGOSTO", "SETTEMBRE", "OTTOBRE", "NOVEMBRE", "DICEMBRE",
]

_MALLS_IT = [
    "LE GRU", "IL CENTRO", "ORIO CENTER", "PORTA DI ROMA", "EUROMA2",
    "CAROSELLO", "FIORDALISO", "CAMPANIA", "GIGLI", "NAVE DE VERO",
]

_SEPA_CAUSALI: Dict[str, List[str]] = {
    "home_rent_mortgage": [
        "CANONE LOCAZIONE MESE {MESE}",
        "AFFITTO APPARTAMENTO RIF. {N4}",
        "RATA MUTUO PRIMA CASA N.{N6}",
        "CANONE AFFITTO CONTRATTO {N4}/{YY}",
    ],
    "home_condo_fees": [
        "SPESE CONDOMINIALI RATA {N1}",
        "QUOTA ORDINARIA CONDOMINIO {MESE}",
        "CONGUAGLIO BILANCIO CONDOMINIALE",
        "SPESE GESTIONE STABILE INT.{N2}",
    ],
    "income_salary": [
        "ACCREDITO STIPENDIO {MESE} {YY}",
        "EMOLUMENTI MENSILI DIPENDENTE",
        "SALDO FATTURA N.{N3}/{YY}",
        "ACCREDITO COMPETENZE {MESE}",
        "ACCREDITO PENSIONE MESE {MESE}",
    ],
    "taxes_income_property": [
        "PAGAMENTO DELEGA F24 ORDINARIO",
        "VERSAMENTO IMU SALDO {YY}",
        "F24 SEMPLIFICATO IRPEF",
        "TRIBUTI ERARIALI COD. 3918",
    ],
    "taxes_fines_penalties": [
        "VERBALE CDS N.{N6}/{YY}",
        "SANZIONE ZTL COMUNALE",
        "PAGAMENTO MULTA POLIZIA LOCALE",
        "CONTRAVVENZIONE STRADALE {N5}",
    ],
    "taxes_public_services": [
        "DIRITTI SEGRETERIA ANAGRAFE",
        "RILASCIO CIE / PASSAPORTO",
        "BOLLETTINO POSTALE DIRITTI STATO",
        "IMPOSTA DI BOLLO TELEMATICA",
    ],
    "family_education_school": [
        "RETTA ASILO NIDO {MESE}",
        "PAGAMENTO MENSA SCOLASTICA",
        "TASSE UNIVERSITARIE RATA {N1}",
        "CONTRIBUTO SCOLASTICO {YY}",
    ],
    "financial_loans_installments": [
        "RATA FINANZIAMENTO N.{N2}/36",
        "ADDEBITO RATA PRESTITO PERSONALE",
        "PIANO RATEALE 1/3",
        "RIMBORSO RATA CREDITO AL CONSUMO",
    ],
    "financial_insurance_pension": [
        "PREMIO POLIZZA VITA N.{N6}",
        "VERSAMENTO FONDO PENSIONE",
        "PREMIO ASSICURAZIONE CASA",
        "POLIZZA INFORTUNI FAMIGLIA",
    ],
    "gifts_charity_ngos": [
        "EROGAZIONE LIBERALE ONLUS",
        "DONAZIONE SOSTEGNO PROGETTO",
        "QUOTA SOSTENITORE MENSILE",
    ],
}

_SEPA_HEAVY_CATS: Set[str] = {
    "home_rent_mortgage", "home_condo_fees", "taxes_income_property",
    "taxes_fines_penalties", "taxes_public_services", "income_salary",
    "financial_loans_installments", "financial_insurance_pension",
}

_SDD_UTILITY_CATS: Set[str] = {
    "home_energy_gas", "home_water_waste", "home_internet_phone",
    "transport_vehicle_insurance_tax", "sport_gym_memberships", "gifts_charity_ngos",
}

_DIGITAL_SUB_CATS: Set[str] = {
    "food_delivery", "leisure_streaming_subscriptions", "leisure_gaming",
    "work_courses_training", "work_software_saas", "travel_flights",
    "travel_lodging", "travel_car_rental", "travel_attractions_tours",
    "shopping_general_marketplace", "transport_ride_sharing",
}

_REFUND_IN_CATS: Set[str] = {"income_refunds_cashback"}
_RESALE_IN_CATS: Set[str] = {"income_resale_secondhand"}
_BANK_FEE_CATS: Set[str] = {"financial_bank_fees"}


def _apply_noise_and_casing(text: str, rng: random.Random) -> str:
    if rng.random() < 0.25:
        text = text.translate(_ACCENT_TRANS)
    r = rng.random()
    if r < 0.58:
        return text.upper()
    if r < 0.85:
        return text.title()
    return text.lower()


def _rand_digits(rng: random.Random, k: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(k))


def _rand_code(rng: random.Random, k: int = 6) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return "".join(rng.choice(alphabet) for _ in range(k))


def render_bank_string(
    micro_cat: str,
    merchant: str,
    scope: str,
    locations: Sequence[Dict[str, str]],
    rng: random.Random,
    force_non_bare: bool = False,
) -> str:
    """Format a clean merchant into a realistic banking string (including ~25% bare fintech strings)."""
    loc = rng.choice(locations)
    city_it = loc["comune"].upper()
    prov_it = loc["provincia"].upper()
    eu_city, eu_country = rng.choice(EU_LOCATIONS)

    city = city_it if scope == "IT" else eu_city
    prov = prov_it if scope == "IT" else eu_country

    dd = f"{rng.randint(1, 28):02d}"
    mm = f"{rng.randint(1, 12):02d}"
    yy = f"{rng.randint(23, 26):02d}"
    hh = f"{rng.randint(7, 23):02d}"
    mi = f"{rng.randint(0, 59):02d}"
    d3 = _rand_digits(rng, 3)
    d4 = _rand_digits(rng, 4)
    d6 = _rand_digits(rng, 6)
    iuv10 = _rand_digits(rng, 10)
    mand_id = f"MND{_rand_digits(rng, 6)}"
    piva = _rand_digits(rng, 11)
    m_up = merchant.strip()

    # ~25% Bare / Minimal Fintech strings (Revolut, N26, Wise, Satispay style)
    if not force_non_bare and micro_cat not in (_REFUND_IN_CATS | _RESALE_IN_CATS) and rng.random() < 0.25:
        if micro_cat == "income_salary":
            bare_choices = [f"Pagamento da {m_up}", f"Bonifico {m_up}", f"Salary {m_up}"]
        elif micro_cat in _SEPA_HEAVY_CATS:
            bare_choices = [f"To {m_up}", f"{m_up}", f"{m_up} {city}"]
        elif micro_cat == "travel_lodging":
            bare_choices = [f"{m_up}*{city}", f"{m_up} {city}", f"{m_up}"]
        else:
            bare_choices = [
                f"{m_up}",
                f"{m_up} {city}",
                f"POS {m_up}",
                f"POS {m_up} S.P.A." if scope == "IT" and rng.random() < 0.2 else f"{m_up} {prov}",
            ]
            if len(m_up) > 14:
                cut = rng.randint(12, min(20, len(m_up) - 1))
                bare_choices.append(f"{m_up[:cut].rstrip()}..")
        return _apply_noise_and_casing(rng.choice(bare_choices), rng)

    causale_tpls = _SEPA_CAUSALI.get(
        micro_cat,
        ["PAGAMENTO SERVIZI RIF. {N4}", "SALDO PRESTAZIONE {MESE}", "DISPOSIZIONE SEPA {N6}"],
    )
    if micro_cat == "home_rent_mortgage":
        m_low = m_up.lower()
        if "locazione" in m_low or "affitto" in m_low:
            causale_tpls = [t for t in causale_tpls if "MUTUO" not in t] or causale_tpls
        elif "mutuo" in m_low or "banca" in m_low or "bank" in m_low:
            causale_tpls = [t for t in causale_tpls if "MUTUO" in t] or causale_tpls
    causale = rng.choice(causale_tpls).format(
        MESE=rng.choice(_MONTHS_IT),
        YY=yy,
        N1=rng.randint(1, 12),
        N2=_rand_digits(rng, 2),
        N3=_rand_digits(rng, 3),
        N4=_rand_digits(rng, 4),
        N5=_rand_digits(rng, 5),
        N6=_rand_digits(rng, 6),
    )

    if micro_cat in _REFUND_IN_CATS:
        tpl = rng.choices(
            [
                f"RIMBORSO {m_up} ORD. {_rand_code(rng, 7)}",
                f"STORNO PAGAMENTO POS {m_up} {city}",
                f"ACCREDITO RESO MERCE {m_up}",
                f"CASHBACK ACCREDITO {m_up} {mm}/{yy}",
                f"REFUND *{m_up} {_rand_code(rng, 6)}",
                f"ACCREDITO STORNO CARTA ***{d3} {m_up}",
            ],
            weights=[0.25, 0.20, 0.20, 0.15, 0.12, 0.08],
            k=1,
        )[0]
        return _apply_noise_and_casing(tpl, rng)

    if micro_cat in _RESALE_IN_CATS:
        tpl = rng.choices(
            [
                f"ACCREDITO BONIFICO DA {m_up} - VENDITA USATO",
                f"{m_up} PAYOUT {_rand_code(rng, 8)}",
                f"BONIFICO SEPA DA {m_up} RIF. {_rand_digits(rng, 6)}",
                f"ACCREDITO {m_up} TRANSFER {city}",
                f"INCASSO VENDITA PRIVATO {m_up}",
            ],
            weights=[0.28, 0.26, 0.20, 0.14, 0.12],
            k=1,
        )[0]
        return _apply_noise_and_casing(tpl, rng)

    if micro_cat in _BANK_FEE_CATS:
        fee_choices = [
            f"ADDEBITO {m_up}",
            f"COMMISSIONI E SPESE {m_up} {mm}/{yy}",
            f"IMPOSTA DI BOLLO E/C {m_up}",
            f"CANONE MENSILE {m_up}",
            f"SPESE TENUTA CONTO {m_up}",
            f"REVOLUT *FEE {m_up}" if "revolut" in m_up.lower() else f"COMPETENZE {m_up}",
        ]
        return _apply_noise_and_casing(rng.choice(fee_choices), rng)

    if micro_cat in _SEPA_HEAVY_CATS:
        if micro_cat == "income_salary":
            choices = [
                f"ACCREDITO BONIFICO DA {m_up} - {causale}",
                f"BONIFICO SEPA STIPENDIO DA {m_up} RIF.{d6}",
                f"ACCREDITO EMOLUMENTI {m_up} {mm}/{yy}",
                f"ORD. {m_up} MOTIVO: {causale}",
                f"SEPA CREDIT TRANSFER {m_up} {city} {prov}",
                f"Pagamento da {m_up}",
            ]
            weights = [0.28, 0.24, 0.14, 0.10, 0.10, 0.14]
        elif micro_cat == "home_rent_mortgage":
            choices = (
                [
                    f"DISPOSIZIONE BONIFICO SEPA A {m_up} - {causale}",
                    f"ADDEBITO DIRETTO SDD A FAVORE DI {m_up} MANDATO {mand_id}",
                    f"BONIFICO SEPA A {m_up} - {causale}",
                    f"SDD CORE {m_up} RIF.{d6} {city}",
                    f"To {m_up}",
                ]
                if scope == "IT"
                else [
                    f"SEPA DIRECT DEBIT {m_up} MANDATE {mand_id}",
                    f"SEPA TRANSFER {m_up} {city} {prov}",
                    f"STANDING ORDER {m_up} REF.{d6}",
                    f"To {m_up}",
                ]
            )
            weights = [0.30, 0.24, 0.20, 0.10, 0.16] if scope == "IT" else [0.32, 0.28, 0.20, 0.20]
        elif micro_cat == "taxes_income_property":
            choices = (
                [
                    f"PAGAMENTO F24 {m_up} {city}",
                    f"PAGOPA {m_up} IUV {iuv10}",
                    f"ADDEBITO {m_up} - {causale}",
                    f"DISPOSIZIONE BONIFICO SEPA A {m_up} - {causale}",
                    f"To {m_up}",
                ]
                if scope == "IT"
                else [
                    f"SEPA DIRECT DEBIT {m_up} REF.{d6}",
                    f"SEPA TRANSFER {m_up} {city} {prov}",
                    f"TAX PAYMENT {m_up} {mm}/{yy}",
                    f"To {m_up}",
                ]
            )
            weights = [0.30, 0.22, 0.20, 0.18, 0.10] if scope == "IT" else [0.34, 0.28, 0.18, 0.20]
        elif micro_cat == "taxes_fines_penalties":
            choices = (
                [
                    f"PAGOPA {m_up} IUV {iuv10}",
                    f"ADDEBITO {m_up} - {causale}",
                    f"PAGAMENTO VERBALE {m_up} {city}",
                    f"DISPOSIZIONE BONIFICO SEPA A {m_up} - {causale}",
                ]
                if scope == "IT"
                else [
                    f"FINE PAYMENT {m_up} REF.{d6}",
                    f"SEPA TRANSFER {m_up} {city} {prov}",
                    f"CARD PAYMENT *{d4} {m_up} {city}",
                ]
            )
            weights = [0.38, 0.25, 0.22, 0.15] if scope == "IT" else [0.45, 0.30, 0.25]
        elif micro_cat == "taxes_public_services":
            choices = (
                [
                    f"PAGOPA {m_up} IUV {iuv10}",
                    f"ADDEBITO {m_up} - {causale}",
                    f"DISPOSIZIONE BONIFICO SEPA A {m_up} - {causale}",
                    f"BOLLETTINO POSTALE {m_up} {city}",
                    f"PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO {m_up} {city}",
                ]
                if scope == "IT"
                else [
                    f"CARD PAYMENT *{d4} {m_up} {city} {prov}",
                    f"SEPA TRANSFER {m_up} REF.{d6}",
                    f"PUBLIC FEE {m_up} {city}",
                ]
            )
            weights = [0.34, 0.22, 0.20, 0.14, 0.10] if scope == "IT" else [0.40, 0.35, 0.25]
        else:
            choices = (
                [
                    f"DISPOSIZIONE BONIFICO SEPA A {m_up} - {causale}",
                    f"ADDEBITO DIRETTO SDD A FAVORE DI {m_up} MANDATO {mand_id}",
                    f"SDD CORE {m_up} RIF.{d6} {city}",
                    f"PAGOPA {m_up} IUV {iuv10}",
                    f"PAYPAL *{m_up} {_rand_code(rng, 6)}",
                    f"To {m_up}",
                ]
                if scope == "IT"
                else [
                    f"SEPA DIRECT DEBIT {m_up} MANDATE {mand_id}",
                    f"SEPA TRANSFER {m_up} {city} {prov}",
                    f"STANDING ORDER {m_up} REF.{d6}",
                    f"To {m_up}",
                ]
            )
            weights = [0.28, 0.28, 0.15, 0.08, 0.10, 0.11] if scope == "IT" else [0.34, 0.28, 0.20, 0.18]
        return _apply_noise_and_casing(rng.choices(choices, weights=weights, k=1)[0], rng)

    if micro_cat in _SDD_UTILITY_CATS:
        if scope == "IT":
            choices = [
                f"ADDEBITO DIRETTO SDD A FAVORE DI {m_up} MANDATO {mand_id}",
                f"SDD CORE {m_up} COD. MANDATO {d6}",
                f"SDD SEPA {m_up} COD. {mand_id}",
                f"PAGOPA {m_up} IUV {iuv10}",
                f"PAGAMENTO CARTA N. ***{d3} {m_up} {city} {prov}",
                f"AUT. {d6} ESERC. {m_up}",
                f"DISPOSIZIONE BONIFICO SEPA A {m_up} - FATTURA {mm}/{yy}",
                f"PAYPAL *{m_up}",
            ]
            w_sdd = [0.24, 0.18, 0.14, 0.12, 0.14, 0.08, 0.05, 0.05]
        else:
            choices = [
                f"SEPA DIRECT DEBIT {m_up} MANDATE {mand_id}",
                f"SDD CORE {m_up} COD. {mand_id}",
                f"CARD PAYMENT *{d4} {m_up} {city} {prov}",
                f"AUT. {d6} ESERC. {m_up}",
                f"REVOLUT *{d4} {m_up} {city}",
                f"RECURRING CARD {m_up} {mm}/{yy}",
            ]
            w_sdd = [0.32, 0.20, 0.20, 0.12, 0.08, 0.08]
        return _apply_noise_and_casing(rng.choices(choices, weights=w_sdd, k=1)[0], rng)

    if micro_cat in _DIGITAL_SUB_CATS:
        if "apple.com/bill" in m_up.lower():
            tpl = rng.choice([
                "APPLE.COM/BILL ITUNES.COM",
                f"PAGAMENTO CARTA N. ***{d3} APPLE.COM/BILL DUBLIN IE",
                f"AUT. {d6} ESERC. APPLE.COM/BILL",
                "APPLE.COM/BILL CORK IE",
            ])
            return _apply_noise_and_casing(tpl, rng)

        choices = [
            f"PAYPAL *{m_up} {_rand_code(rng, 6)}",
            f"STRIPE*{m_up}",
            f"GOOGLE *{m_up}",
            f"KLARNA*{m_up}",
            f"PAGAMENTO CARTA N. ***{d3} {m_up} {city} {prov}",
            f"AUT. {d6} ESERC. {m_up}",
            f"PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO {m_up} {city}",
            f"REVOLUT *{d4} {m_up} {city}",
            f"N26 {m_up} {city} {prov}",
            f"BBVA CARTA *{d4} {m_up}",
            f"APPLE PAY *{m_up} {city}",
            f"GOOGLE PAY *{m_up}",
            f"SDD CORE {m_up} COD. {mand_id}",
        ]
        w = [0.18, 0.12, 0.07, 0.07, 0.12, 0.09, 0.08, 0.06, 0.05, 0.04, 0.04, 0.04, 0.04]
        return _apply_noise_and_casing(rng.choices(choices, weights=w, k=1)[0], rng)

    # Physical POS / Retail / Hospitality / Healthcare / Sport / Vices
    mall = rng.choice(_MALLS_IT)
    if scope == "IT":
        choices = [
            f"PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO {m_up} {city}",
            f"PAGAMENTO CARTA N. ***{d3} {m_up} {city} {prov}",
            f"AUT. {d6} ESERC. {m_up}",
            f"SumUp *{m_up} {city}",
            f"SQ *{m_up}",
            f"GOOGLE PAY *{m_up} {city}",
            f"APPLE PAY *{m_up} {city}",
            f"SATISPAY *{m_up}",
            f"POS {m_up} {city} {prov}",
            f"POS {m_up} C.COMM. {mall}",
            f"POS {m_up} S.P.A.",
            f"AMEX *{m_up} {city}",
            f"KLARNA*{m_up}",
            f"N26 {m_up} {city}",
            f"{m_up} P.IVA {piva} {city}",
            f"PAYPAL *{m_up}",
        ]
        weights = [0.16, 0.15, 0.11, 0.08, 0.04, 0.07, 0.07, 0.05, 0.07, 0.03, 0.03, 0.03, 0.03, 0.02, 0.03, 0.03]
    else:
        choices = [
            f"CARD PAYMENT *{d4} {m_up} {city} {prov}",
            f"PAGAMENTO CARTA N. ***{d3} {m_up} {city} {prov}",
            f"AUT. {d6} ESERC. {m_up}",
            f"SumUp *{m_up} {city}",
            f"SQ *{m_up}",
            f"GOOGLE PAY *{m_up} {city}",
            f"APPLE PAY *{m_up} {city}",
            f"REVOLUT *{d4} {m_up} {city}",
            f"N26 {m_up} {city} {prov}",
            f"AMEX *{m_up} {city}",
            f"PAYPAL *{m_up}",
        ]
        weights = [0.19, 0.14, 0.11, 0.08, 0.05, 0.08, 0.08, 0.10, 0.07, 0.05, 0.05]
    tpl = rng.choices(choices, weights=weights, k=1)[0]

    # Realistic CBI/Fineco/Revolut POS truncation
    trunc_r = rng.random()
    if trunc_r < 0.12:
        trunc_len = rng.choice([18, 20, 24])
        short = f"POS {m_up} {city}"[:trunc_len].strip()
        if len(short) >= 8:
            tpl = short
    elif trunc_r < 0.20:
        rev_len = rng.choice([18, 20, 22])
        if len(m_up) > rev_len:
            tpl = f"{m_up[:rev_len].rstrip()}.."

    return _apply_noise_and_casing(tpl, rng)


# ---------------------------------------------------------------------------
# 8. Strengthened Hard Negatives (Shared Brands Disambiguated by Context/[DIR|BUCKET])
# ---------------------------------------------------------------------------

# Format: list of (micro_cat, merchant, scope, templates, optional_amount_bounds)
# Applied across train, val_seen, and test_seen with strict unseen raw_text separation.
HARD_NEGATIVES_SPEC: List[Tuple[str, str, str, List[str], Optional[Tuple[float, float, float]]]] = [
    ("shopping_clothing_shoes", "Zara", "IT", [
        "PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO ZARA {city}",
        "ZARA ITALIA S.R.L. {city} {prov}",
        "PAYPAL *ZARA.COM {city}",
        "ZARA {city} {prov}",
    ], None),
    ("shopping_home_furniture", "Zara Home", "IT", [
        "ZARA HOME C.COMM. CAROSELLO {city}",
        "PAGAMENTO CARTA N. ***{d3} ZARA HOME {city} {prov}",
        "ZARA HOME ITALIA S.R.L. {city}",
        "ZARA HOME {city}",
    ], None),
    ("shopping_electronics", "Apple Store", "IT", [
        "APPLE STORE {city}",
        "PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO APPLE STORE {city}",
        "APPLE RETAIL ITALIA S.R.L. {city}",
    ], (149.0, 599.0, 1599.0)),
    ("leisure_streaming_subscriptions", "Apple.com/bill", "EU", [
        "APPLE.COM/BILL ITUNES.COM {city}",
        "PAGAMENTO CARTA N. ***{d3} APPLE.COM/BILL CORK IE",
        "AUT. {d6} ESERC. APPLE.COM/BILL",
        "APPLE PAY *APPLE.COM/BILL {code6}",
        "APPLE.COM/BILL DUBLIN IE",
    ], (2.99, 9.99, 24.99)),
    ("work_software_saas", "Apple.com/bill iCloud", "EU", [
        "APPLE.COM/BILL ICLOUD+ STORAGE {code6}",
        "APPLE.COM/BILL ICLOUD PRO {city}",
    ], (0.99, 2.99, 9.99)),
    ("shopping_electronics", "Google Store", "EU", [
        "GOOGLE STORE HARDWARE {city} {prov}",
        "AUT. {d6} ESERC. GOOGLE STORE PIXEL",
    ], (149.0, 499.0, 1199.0)),
    ("leisure_streaming_subscriptions", "Google *One", "EU", [
        "GOOGLE *GOOGLE ONE {city}",
        "GOOGLE *GOOGLE ONE G.CO/HELPPAY {code6}",
        "GOOGLE *YOUTUBE PREMIUM {city}",
        "GOOGLE *YOUTUBE MUSIC {code6}",
    ], (1.99, 9.99, 19.99)),
    ("work_software_saas", "Google *Workspace", "IT", [
        "GOOGLE *WORKSPACE {city}",
        "GOOGLE *CLOUD PLATFORM {code6}",
    ], (6.0, 14.0, 45.0)),
    ("shopping_general_marketplace", "Amzn Mktp", "EU", [
        "AMZN MKTP IT*{code6} {city}",
        "AMAZON.IT* {code6} LUXEMBOURG",
        "PAGAMENTO CARTA N. ***{d3} AMZN MKTP IT {code6}",
        "AUT. {d6} ESERC. AMZN MKTP {code6}",
    ], None),
    ("income_refunds_cashback", "Amzn Mktp", "EU", [
        "RIMBORSO AMZN MKTP IT*{code6}",
        "ACCREDITO RESO AMAZON.IT* {code6}",
        "STORNO AMZN MKTP {city} {code6}",
        "AMZN MKTP IT*{code6} LUXEMBOURG",
    ], None),
    ("leisure_streaming_subscriptions", "Amazon Prime", "EU", [
        "AMAZON PRIME*{code6} LUXEMBOURG",
        "PRIME VIDEO CHANNELS {code6}",
    ], (4.99, 4.99, 9.99)),
    ("food_groceries", "Conad", "IT", [
        "CONAD SUPERSTORE {city} {prov}",
        "PAGAMENTO POS CARTA *{d4} DEL {dd}/{mm}/{yy} ORE {hh}:{mi} PRESSO CONAD {city}",
        "POS CONAD {city}",
    ], None),
    ("health_pharmacy", "Parafarmacia Conad", "IT", [
        "PARAFARMACIA CONAD {city} {prov}",
        "PAGAMENTO CARTA N. ***{d3} PARAFARMACIA CONAD {city}",
        "AUT. {d6} ESERC. PARAFARMACIA CONAD {city}",
    ], None),
    ("transport_fuel_ev", "Conad Self 24H", "IT", [
        "CONAD SELF 24H {city} {prov}",
        "AUT. {d6} ESERC. CONAD SELF CARBURANTI {city}",
        "POS CONAD SELF 24H {city}",
    ], None),
    ("food_groceries", "Esselunga", "IT", [
        "ESSELUNGA S.P.A. {city} {prov}",
        "POS ESSELUNGA {city}",
        "POS ESSELUNGA S.P.A. {prov}",
        "ESSELUNGA {city}",
    ], None),
    ("food_delivery", "Esselunga a Casa", "IT", [
        "ESSELUNGA A CASA {city}",
        "APPLE PAY *ESSELUNGA A CASA {city}",
    ], None),
    ("health_pharmacy", "Parafarmacia Esselunga", "IT", [
        "PARAFARMACIA ESSELUNGA {city} {prov}",
        "AUT. {d6} ESERC. PARAFARMACIA ESSELUNGA {city}",
    ], None),
    ("transport_fuel_ev", "Eni", "IT", [
        "ENI STATION {d4} {city}",
        "ENI SELF 24H {city} {prov}",
        "ENILIVE STATION {city}",
        "PAGAMENTO POS ENI {city}",
        "ENI {city}",
    ], (15.0, 50.0, 110.0)),
    ("home_energy_gas", "Eni Plenitude", "IT", [
        "ADDEBITO DIRETTO SDD ENI PLENITUDE {mand_id}",
        "SDD CORE ENI PLENITUDE LUCE GAS {code6}",
        "ENI PLENITUDE BOLLETTA {city}",
    ], (45.0, 110.0, 380.0)),
    ("financial_loans_installments", "Klarna Rata", "EU", [
        "KLARNA*RATA MENSILE {code6}",
        "KLARNA*PIANO RATEALE 1/3 {code6}",
        "PAYPAL *PAGA IN 3 RATE RATA {code6}",
        "SCALAPAY *RATA {d3} {city}",
    ], (15.0, 55.0, 250.0)),
    ("transport_vehicle_insurance_tax", "UnipolSai Auto", "IT", [
        "UNIPOLSAI POLIZZA RCA AUTO TARGA {code6}",
        "ALLIANZ DIRECT RCA AUTO {city}",
    ], (120.0, 380.0, 1100.0)),
    ("financial_insurance_pension", "UnipolSai Previdenza", "IT", [
        "UNIPOLSAI PREVIDENZA FONDO PENSIONE {code6}",
        "ALLIANZ VITA PREVIDENZA {city}",
    ], (80.0, 200.0, 750.0)),
    ("shopping_clothing_shoes", "Vinted", "EU", [
        "VINTED.IT VILNIUS {code6}",
        "PAYPAL *VINTED UAB {code6}",
        "AUT. {d6} ESERC. VINTED PURCHASE",
    ], None),
    ("income_resale_secondhand", "Vinted", "EU", [
        "ACCREDITO BONIFICO DA VINTED UAB {code6}",
        "VINTED PAYOUT MANGOPAY {code6}",
        "BONIFICO SEPA VINTED TRANSFER {code6}",
    ], None),
    ("food_delivery", "Uber Eats", "EU", [
        "PAYPAL *UBER EATS {city}",
        "UBER *EATS {city} {code6}",
    ], None),
    ("transport_ride_sharing", "Uber Trip", "EU", [
        "PAYPAL *UBER TRIP {city}",
        "UBER *TRIP {city} {code6}",
    ], None),
    ("taxes_income_property", "Finanzamt", "EU", [
        "TO FINANZAMT OSTERREICH {code6}",
        "SEPA FINANZAMT STEUER {city}",
    ], (80.0, 280.0, 1800.0)),
]


def render_hard_negative(
    spec: Tuple[str, str, str, List[str], Optional[Tuple[float, float, float]]],
    locations: Sequence[Dict[str, str]],
    rng: random.Random,
) -> Dict[str, object]:
    micro_cat, merchant, scope, templates, override_bounds = spec
    loc = rng.choice(locations)
    eu_city, eu_country = rng.choice(EU_LOCATIONS)
    city = loc["comune"].upper() if scope == "IT" else eu_city
    prov = loc["provincia"].upper() if scope == "IT" else eu_country
    tpl = rng.choice(templates)
    raw_text = tpl.format(
        city=city,
        prov=prov,
        d3=_rand_digits(rng, 3),
        d4=_rand_digits(rng, 4),
        d6=_rand_digits(rng, 6),
        dd=f"{rng.randint(1, 28):02d}",
        mm=f"{rng.randint(1, 12):02d}",
        yy=f"{rng.randint(23, 26):02d}",
        hh=f"{rng.randint(8, 22):02d}",
        mi=f"{rng.randint(0, 59):02d}",
        code6=_rand_code(rng, 6),
        mand_id=f"MND{_rand_digits(rng, 6)}",
    )
    raw_text = _apply_noise_and_casing(raw_text, rng)
    direction, amount = sample_amount(micro_cat, rng, override_bounds=override_bounds)
    bucket = amount_to_bucket(amount)
    model_input = (
        f"[{direction}] {raw_text}"
        if rng.random() < 0.15
        else f"[{direction} | {bucket}] {raw_text}"
    )
    return {
        "text": model_input,
        "raw_text": raw_text,
        "direction": direction,
        "amount": amount,
        "bucket": bucket,
        "micro_category": micro_cat,
        "macro_category": MICRO_TO_MACRO[micro_cat],
        "scope": scope,
        "merchant": merchant,
    }


# ---------------------------------------------------------------------------
# 9. Stratified Allocation & Dual-Regime Record Generation
# ---------------------------------------------------------------------------

def allocate_counts_per_category(total_rows: int) -> Dict[str, int]:
    n_cats = len(ALL_MICROS)
    base, rem = divmod(total_rows, n_cats)
    return {micro: base + (1 if idx < rem else 0) for idx, micro in enumerate(ALL_MICROS)}


def allocate_eu_counts(cat_totals: Dict[str, int], target_it_ratio: float) -> Dict[str, int]:
    total_rows = sum(cat_totals.values())
    target_eu_total = round(total_rows * (1.0 - target_it_ratio))
    weights = {m: BASE_EU_AFFINITY.get(m, 0.20) for m in ALL_MICROS}
    max_eu = {m: int(round(cat_totals[m] * 0.75)) for m in ALL_MICROS}

    lo, hi = 0.0, 20.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        est = sum(min(max_eu[m], int(round(cat_totals[m] * min(0.75, weights[m] * mid)))) for m in ALL_MICROS)
        if est < target_eu_total:
            lo = mid
        else:
            hi = mid

    k = 0.5 * (lo + hi)
    eu_counts = {m: min(max_eu[m], int(round(cat_totals[m] * min(0.75, weights[m] * k)))) for m in ALL_MICROS}
    current = sum(eu_counts.values())
    if current < target_eu_total:
        cands = sorted([m for m in ALL_MICROS if eu_counts[m] < max_eu[m]], key=lambda m: weights[m], reverse=True)
        idx = 0
        while current < target_eu_total and cands:
            m = cands[idx % len(cands)]
            if eu_counts[m] < max_eu[m]:
                eu_counts[m] += 1
                current += 1
            idx += 1
    elif current > target_eu_total:
        cands = sorted([m for m in ALL_MICROS if eu_counts[m] > 0], key=lambda m: weights[m])
        idx = 0
        while current > target_eu_total and cands:
            m = cands[idx % len(cands)]
            if eu_counts[m] > 0:
                eu_counts[m] -= 1
                current -= 1
            idx += 1
    return eu_counts


def _make_record(
    micro: str,
    merchant: str,
    scope: str,
    raw_text: str,
    rng: random.Random,
    eval_regime: str,
) -> Dict[str, object]:
    direction, amount = sample_amount(micro, rng)
    bucket = amount_to_bucket(amount)
    model_input = (
        f"[{direction}] {raw_text}"
        if rng.random() < 0.15
        else f"[{direction} | {bucket}] {raw_text}"
    )
    return {
        "text": model_input,
        "raw_text": raw_text,
        "direction": direction,
        "amount": amount,
        "bucket": bucket,
        "micro_category": micro,
        "macro_category": MICRO_TO_MACRO[micro],
        "scope": scope,
        "merchant": merchant,
        "eval_regime": eval_regime,
    }


def generate_split_records(
    split: str,
    total_rows: int,
    it_ratio: float,
    pools: Dict[str, Any],
    locations: Sequence[Dict[str, str]],
    rng: random.Random,
    seen_share: float,
    forbidden_seen_raw_texts: Optional[Set[str]] = None,
    record_seen_raw_texts: Optional[Set[str]] = None,
    hard_negative_ratio: float = 0.06,
) -> List[Dict[str, object]]:
    """Generate stratified records with dual-regime control and zero raw_text leakage."""
    cat_totals = allocate_counts_per_category(total_rows)
    eu_counts = allocate_eu_counts(cat_totals, it_ratio)

    hn_by_cat_scope: Dict[Tuple[str, str], List[Tuple[str, str, str, List[str], Optional[Tuple[float, float, float]]]]] = defaultdict(list)
    for spec in HARD_NEGATIVES_SPEC:
        hn_by_cat_scope[(spec[0], spec[2])].append(spec)

    records: List[Dict[str, object]] = []
    for micro in ALL_MICROS:
        n_total = cat_totals[micro]
        n_eu = eu_counts[micro]
        n_it = n_total - n_eu

        for scope_name, count in (("IT", n_it), ("EU", n_eu)):
            if count <= 0:
                continue
            tier1_pool = pools["tier1"][micro][scope_name] or pools["tier1"][micro]["IT"]
            unseen_pool = pools["unseen"][micro][split][scope_name] or pools["unseen"][micro][split]["IT"]
            if not unseen_pool:
                alt = "EU" if scope_name == "IT" else "IT"
                unseen_pool = pools["unseen"][micro][split][alt]

            n_seen = round(count * seen_share)
            n_unseen = count - n_seen

            hn_specs = hn_by_cat_scope.get((micro, scope_name), [])
            n_hn = min(n_seen, max(1 if hn_specs and n_seen >= 8 else 0, int(round(n_seen * hard_negative_ratio)))) if hn_specs else 0
            n_seen_reg = n_seen - n_hn

            # Tier-1 Seen Brands (with bare fintech + diverse templates; disjoint raw_text in val/test)
            for _ in range(n_seen_reg):
                merchant = rng.choice(tier1_pool)
                raw_text = ""
                for attempt in range(25):
                    cand = render_bank_string(
                        micro, merchant, scope_name, locations, rng,
                        force_non_bare=(attempt >= 5),
                    )
                    if forbidden_seen_raw_texts is None or cand.lower() not in forbidden_seen_raw_texts:
                        raw_text = cand
                        break
                else:
                    raw_text = f"{cand} RIF.{_rand_digits(rng, 6)}"
                if record_seen_raw_texts is not None:
                    record_seen_raw_texts.add(raw_text.lower())
                records.append(_make_record(micro, merchant, scope_name, raw_text, rng, "seen_brand"))

            # Hard Negatives
            for _ in range(n_hn):
                rec = None
                for _ in range(25):
                    cand_rec = render_hard_negative(rng.choice(hn_specs), locations, rng)
                    if forbidden_seen_raw_texts is None or str(cand_rec["raw_text"]).lower() not in forbidden_seen_raw_texts:
                        rec = cand_rec
                        break
                if rec is None:
                    rec = render_hard_negative(rng.choice(hn_specs), locations, rng)
                    rec["raw_text"] = f"{rec['raw_text']} {_rand_code(rng, 5)}"
                    rec["text"] = f"[{rec['direction']} | {rec['bucket']}] {rec['raw_text']}"
                rec["eval_regime"] = "seen_brand"
                if record_seen_raw_texts is not None:
                    record_seen_raw_texts.add(str(rec["raw_text"]).lower())
                records.append(rec)

            # Tier-2/Tier-3 Entities (strictly entity-disjoint across train/val/test)
            for _ in range(n_unseen):
                merchant = rng.choice(unseen_pool)
                raw_text = render_bank_string(micro, merchant, scope_name, locations, rng)
                records.append(_make_record(micro, merchant, scope_name, raw_text, rng, "unseen_entity"))

    rng.shuffle(records)
    return records


def write_jsonl(path: Path, records: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_preview_csv(
    path: Path,
    train_records: Sequence[Dict[str, object]],
    test_records: Sequence[Dict[str, object]],
    sample_size: int,
    rng: random.Random,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    half = sample_size // 2
    preview = list(test_records[:min(len(test_records), half)]) + list(train_records[:min(len(train_records), sample_size - half)])
    rng.shuffle(preview)
    fieldnames = [
        "text", "raw_text", "direction", "amount", "bucket",
        "micro_category", "macro_category", "scope", "merchant", "eval_regime",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in preview:
            writer.writerow(row)


def print_summary(name: str, records: Sequence[Dict[str, object]]) -> None:
    total = len(records)
    if total == 0:
        print(f"  {name}: 0 righe")
        return
    scope_counts = Counter(r["scope"] for r in records)
    dir_counts = Counter(r["direction"] for r in records)
    micro_counts = Counter(r["micro_category"] for r in records)
    reg_counts = Counter(r["eval_regime"] for r in records)
    bucket_drop = sum(1 for r in records if "| " not in str(r["text"]).split("]")[0])
    print(
        f"  {name}: {total:,} righe | 53/53={len(micro_counts)} "
        f"(min={min(micro_counts.values())}, max={max(micro_counts.values())}) | "
        f"IT={100.0 * scope_counts['IT'] / total:.1f}% EU={100.0 * scope_counts['EU'] / total:.1f}% | "
        f"seen={reg_counts['seen_brand']:,} unseen={reg_counts['unseen_entity']:,} | "
        f"OUT={dir_counts['OUT']:,} IN={dir_counts['IN']:,} | "
        f"dropout={100.0 * bucket_drop / total:.1f}%"
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera train/val/test JSONL v1.0 (100k righe di default) per Expense Categorizer."
    )
    parser.add_argument("--merchants-file", type=Path, default=Path("data/merchants_registry.json"))
    parser.add_argument("--locations-file", type=Path, default=Path("data/italian_locations.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--total-samples", type=int, default=100000)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--it-ratio", type=float, default=0.80)
    parser.add_argument("--sample-preview-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    rng = random.Random(args.seed)

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio deve essere < 1.0")

    locations = load_locations(args.locations_file)
    registry = load_merchants_registry(args.merchants_file)
    pools = build_tiered_split_pools(
        registry=registry,
        rng=rng,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    n_train = round(args.total_samples * args.train_ratio)
    n_val = round(args.total_samples * args.val_ratio)
    n_test = args.total_samples - n_train - n_val

    print(f"Generazione dataset v1.0 ({args.total_samples:,} righe -> {n_train:,} train / {n_val:,} val / {n_test:,} test)...")
    train_seen_raws: Set[str] = set()
    train_records = generate_split_records(
        split="train",
        total_rows=n_train,
        it_ratio=args.it_ratio,
        pools=pools,
        locations=locations,
        rng=rng,
        seen_share=0.65,  # 65% Tier-1 flagship brands, 35% Tier-2/Tier-3 entities
        forbidden_seen_raw_texts=None,
        record_seen_raw_texts=train_seen_raws,
    )

    val_seen_raws: Set[str] = set()
    val_records = generate_split_records(
        split="val",
        total_rows=n_val,
        it_ratio=args.it_ratio,
        pools=pools,
        locations=locations,
        rng=rng,
        seen_share=0.50,  # 50% seen_brand (unseen raw_text), 50% strictly unseen entities
        forbidden_seen_raw_texts=train_seen_raws,
        record_seen_raw_texts=val_seen_raws,
    )

    forbidden_for_test = train_seen_raws | val_seen_raws
    test_records = generate_split_records(
        split="test",
        total_rows=n_test,
        it_ratio=args.it_ratio,
        pools=pools,
        locations=locations,
        rng=rng,
        seen_share=0.50,  # 5k test_seen_brands + 5k test_unseen_entities
        forbidden_seen_raw_texts=forbidden_for_test,
        record_seen_raw_texts=None,
    )

    test_seen_records = [r for r in test_records if r["eval_regime"] == "seen_brand"]
    test_unseen_records = [r for r in test_records if r["eval_regime"] == "unseen_entity"]

    # Integrity checks:
    # 1. Zero exact raw_text overlap between train and test_seen_brands
    overlap_raw = {str(r["raw_text"]).lower() for r in test_seen_records} & train_seen_raws
    assert not overlap_raw, f"Exact raw_text collision between train and test_seen: {list(overlap_raw)[:5]}"

    # 2. Zero normalized merchant key overlap on unseen_entity across train/val/test
    for micro in ALL_MICROS:
        tr_u = {normalize_merchant_key(str(r["merchant"])) for r in train_records if r["micro_category"] == micro and r["eval_regime"] == "unseen_entity"}
        va_u = {normalize_merchant_key(str(r["merchant"])) for r in val_records if r["micro_category"] == micro and r["eval_regime"] == "unseen_entity"}
        te_u = {normalize_merchant_key(str(r["merchant"])) for r in test_unseen_records if r["micro_category"] == micro}
        assert not (tr_u & va_u), f"Unseen leakage train/val in {micro}: {tr_u & va_u}"
        assert not (tr_u & te_u), f"Unseen leakage train/test in {micro}: {tr_u & te_u}"
        assert not (va_u & te_u), f"Unseen leakage val/test in {micro}: {va_u & te_u}"

    out_dir = args.output_dir
    write_jsonl(out_dir / "train_dataset.jsonl", train_records)
    write_jsonl(out_dir / "val_dataset.jsonl", val_records)
    write_jsonl(out_dir / "test_dataset.jsonl", test_records)
    write_jsonl(out_dir / "test_seen_brands.jsonl", test_seen_records)
    write_jsonl(out_dir / "test_unseen_entities.jsonl", test_unseen_records)
    write_preview_csv(out_dir / "sample_preview_500.csv", train_records, test_records, args.sample_preview_size, rng)

    print("Statistiche Dataset v1.0:")
    print_summary("TRAIN      ", train_records)
    print_summary("VAL        ", val_records)
    print_summary("TEST (ALL) ", test_records)
    print_summary("TEST SEEN  ", test_seen_records)
    print_summary("TEST UNSEEN", test_unseen_records)


if __name__ == "__main__":
    main()
