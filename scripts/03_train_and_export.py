#!/usr/bin/env python3
"""v1.0 Training, Prune-First Vocabulary Pruning & Validation-Driven ONNX INT8 Export.

Designed to run standalone on Google Colab GPU (via google-colab-cli or notebook)
as well as on local CUDA GPUs (e.g. consumer 4-8 GB VRAM GPUs with --batch-size 64 --grad-accum 4).
Zero dependency on `optimum` or `sentence-transformers` at runtime: uses PyTorch,
Transformers, ONNX, and ONNX Runtime directly.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast, get_cosine_schedule_with_warmup

# ---------------------------------------------------------------------------
# 1. Canonical Taxonomy (15 Macro x 53 Micro, Bilingual IT + EN)
# ---------------------------------------------------------------------------

MACRO_TO_MICROS: Dict[str, List[str]] = {
    "food_dining": ["food_groceries", "food_restaurants", "food_bars_cafes", "food_delivery"],
    "home_utilities": [
        "home_rent_mortgage", "home_energy_gas", "home_water_waste",
        "home_internet_phone", "home_maintenance_diy", "home_condo_fees",
    ],
    "transport_mobility": [
        "transport_fuel_ev", "transport_public_transit", "transport_toll_parking",
        "transport_ride_sharing", "transport_vehicle_insurance_tax",
    ],
    "shopping_goods": [
        "shopping_clothing_shoes", "shopping_electronics",
        "shopping_home_furniture", "shopping_general_marketplace",
    ],
    "health_personal_care": [
        "health_pharmacy", "health_medical_visits",
        "health_dentist_optics", "health_personal_grooming",
    ],
    "leisure_entertainment": [
        "leisure_streaming_subscriptions", "leisure_cinema_theatre_events",
        "leisure_books_culture", "leisure_gaming",
    ],
    "sport_fitness": ["sport_gym_memberships", "sport_equipment_wear", "sport_wellness_spa"],
    "travel_vacation": [
        "travel_flights", "travel_lodging", "travel_car_rental", "travel_attractions_tours",
    ],
    "family_pets": ["family_education_school", "family_baby_toys", "family_pets_care"],
    "financial_banking": [
        "financial_bank_fees", "financial_loans_installments", "financial_insurance_pension",
    ],
    "taxes_government": [
        "taxes_income_property", "taxes_fines_penalties", "taxes_public_services",
    ],
    "work_education_tech": [
        "work_courses_training", "work_software_saas", "work_office_coworking",
    ],
    "gifts_donations": ["gifts_personal", "gifts_charity_ngos"],
    "personal_vices": ["vices_tobacco", "vices_lottery_betting"],
    "income_inflow": ["income_salary", "income_refunds_cashback", "income_resale_secondhand"],
}

MICRO_TO_MACRO: Dict[str, str] = {
    micro: macro for macro, micros in MACRO_TO_MICROS.items() for micro in micros
}
ALL_MICROS: List[str] = list(MICRO_TO_MACRO.keys())
MICRO_TO_IDX: Dict[str, int] = {m: i for i, m in enumerate(ALL_MICROS)}

MACRO_LABELS_IT: Dict[str, str] = {
    "food_dining": "Alimentari & Ristorazione",
    "home_utilities": "Casa & Utenze",
    "transport_mobility": "Trasporti & Mobilità",
    "shopping_goods": "Shopping & Beni di Consumo",
    "health_personal_care": "Salute & Cura Personale",
    "leisure_entertainment": "Svago, Cultura & Media",
    "sport_fitness": "Sport & Fitness",
    "travel_vacation": "Viaggi & Vacanze",
    "family_pets": "Famiglia, Scuola & Animali",
    "financial_banking": "Banca, Finanza & Assicurazioni",
    "taxes_government": "Tasse, Multe & Pubblica Amministrazione",
    "work_education_tech": "Lavoro, Formazione & Software",
    "gifts_donations": "Regali & Donazioni",
    "personal_vices": "Tabacchi, Scommesse & Lotterie",
    "income_inflow": "Entrate, Stipendi & Rimborsi",
}

MACRO_LABELS_EN: Dict[str, str] = {
    "food_dining": "Food & Dining",
    "home_utilities": "Home & Utilities",
    "transport_mobility": "Transport & Mobility",
    "shopping_goods": "Shopping & Consumer Goods",
    "health_personal_care": "Health & Personal Care",
    "leisure_entertainment": "Leisure, Culture & Media",
    "sport_fitness": "Sport & Fitness",
    "travel_vacation": "Travel & Vacation",
    "family_pets": "Family, School & Pets",
    "financial_banking": "Banking, Finance & Insurance",
    "taxes_government": "Taxes, Fines & Public Admin",
    "work_education_tech": "Work, Education & SaaS",
    "gifts_donations": "Gifts & Donations",
    "personal_vices": "Tobacco & Betting",
    "income_inflow": "Income, Refunds & Resale",
}

MICRO_LABELS_IT: Dict[str, str] = {
    "food_groceries": "Supermercati & Alimentari",
    "food_restaurants": "Ristoranti & Pizzerie",
    "food_bars_cafes": "Bar, Caffetterie & Fast Food",
    "food_delivery": "Consegna Cibo a Domicilio",
    "home_rent_mortgage": "Affitto & Mutuo Casa",
    "home_energy_gas": "Bollette Luce & Gas",
    "home_water_waste": "Bollette Acqua & Rifiuti (TARI)",
    "home_internet_phone": "Fibra, Internet & Telefonia",
    "home_maintenance_diy": "Bricolage, Ferramenta & Riparazioni",
    "home_condo_fees": "Spese Condominiali",
    "transport_fuel_ev": "Carburante & Ricarica EV",
    "transport_public_transit": "Treni, Metro & Trasporto Pubblico",
    "transport_toll_parking": "Pedaggi Autostradali & Parcheggi",
    "transport_ride_sharing": "Taxi, Ride Sharing & Monopattini",
    "transport_vehicle_insurance_tax": "Assicurazione Auto, Bollo & Revisione",
    "shopping_clothing_shoes": "Abbigliamento, Scarpe & Moda",
    "shopping_electronics": "Elettronica, Smartphone & Tech",
    "shopping_home_furniture": "Arredamento & Casa",
    "shopping_general_marketplace": "E-commerce & Grandi Magazzini",
    "health_pharmacy": "Farmacia & Parafarmacia",
    "health_medical_visits": "Visite Mediche & Analisi Cliniche",
    "health_dentist_optics": "Dentista & Ottica",
    "health_personal_grooming": "Parrucchiere, Barbiere & Estetica",
    "leisure_streaming_subscriptions": "Streaming Video, Musica & Abbonamenti",
    "leisure_cinema_theatre_events": "Cinema, Concerti, Teatro & Eventi",
    "leisure_books_culture": "Libri, Fumetti & Giornali",
    "leisure_gaming": "Videogiochi & Gaming",
    "sport_gym_memberships": "Palestra, Piscina & Abbonamenti Sportivi",
    "sport_equipment_wear": "Abbigliamento & Attrezzatura Sportiva",
    "sport_wellness_spa": "Terme, Spa & Benessere",
    "travel_flights": "Voli Aerei",
    "travel_lodging": "Hotel, B&B & Alloggi",
    "travel_car_rental": "Noleggio Auto & Camper",
    "travel_attractions_tours": "Musei, Attrazioni & Tour",
    "family_education_school": "Scuola, Asilo, Mensa & Università",
    "family_baby_toys": "Infanzia, Neonati & Giocattoli",
    "family_pets_care": "Animali Domestici & Veterinario",
    "financial_bank_fees": "Canoni Bancari & Commissioni",
    "financial_loans_installments": "Prestiti, Finanziamenti & Rate",
    "financial_insurance_pension": "Polizze Vita & Previdenza",
    "taxes_income_property": "F24, Imposte, IMU & Contributi",
    "taxes_fines_penalties": "Multe & Sanzioni Amministrative",
    "taxes_public_services": "Bollettini Postali, PagoPA & Documenti",
    "work_courses_training": "Corsi Professionali & Formazione",
    "work_software_saas": "Software, AI, Cloud & Domini SaaS",
    "work_office_coworking": "Coworking, Cancelleria & Ufficio",
    "gifts_personal": "Regali, Fiori & Gioielleria",
    "gifts_charity_ngos": "Donazioni & Enti Benefici",
    "vices_tobacco": "Tabaccheria & Sigarette Elettroniche",
    "vices_lottery_betting": "Scommesse, Lotterie & Gratta e Vinci",
    "income_salary": "Stipendio, Pensione & Fatture Incassate",
    "income_refunds_cashback": "Rimborsi Resi & Cashback",
    "income_resale_secondhand": "Vendite Usato tra Privati",
}

MICRO_LABELS_EN: Dict[str, str] = {
    "food_groceries": "Groceries & Supermarkets",
    "food_restaurants": "Restaurants & Dining Out",
    "food_bars_cafes": "Bars, Cafes & Fast Food",
    "food_delivery": "Food Delivery",
    "home_rent_mortgage": "Rent & Mortgage",
    "home_energy_gas": "Electricity & Gas",
    "home_water_waste": "Water & Waste Utility",
    "home_internet_phone": "Internet, Fiber & Mobile",
    "home_maintenance_diy": "Home Maintenance & DIY",
    "home_condo_fees": "Condominium & HOA Fees",
    "transport_fuel_ev": "Fuel & EV Charging",
    "transport_public_transit": "Trains, Metro & Public Transit",
    "transport_toll_parking": "Tolls & Parking",
    "transport_ride_sharing": "Taxi, Ride-Hailing & Sharing",
    "transport_vehicle_insurance_tax": "Vehicle Insurance, Tax & Service",
    "shopping_clothing_shoes": "Clothing, Shoes & Fashion",
    "shopping_electronics": "Electronics & Tech",
    "shopping_home_furniture": "Home Furniture & Decor",
    "shopping_general_marketplace": "Marketplaces & Dept. Stores",
    "health_pharmacy": "Pharmacy & Healthcare OTC",
    "health_medical_visits": "Medical Visits & Lab Tests",
    "health_dentist_optics": "Dentist & Optician",
    "health_personal_grooming": "Hair, Beauty & Personal Care",
    "leisure_streaming_subscriptions": "Streaming & Digital Subscriptions",
    "leisure_cinema_theatre_events": "Cinema, Concerts & Events",
    "leisure_books_culture": "Books, Press & Culture",
    "leisure_gaming": "Video Games & Gaming",
    "sport_gym_memberships": "Gym & Sports Memberships",
    "sport_equipment_wear": "Sportswear & Equipment",
    "sport_wellness_spa": "Spa, Thermal & Wellness",
    "travel_flights": "Flights & Airlines",
    "travel_lodging": "Hotels & Lodging",
    "travel_car_rental": "Car & Camper Rental",
    "travel_attractions_tours": "Museums, Tours & Attractions",
    "family_education_school": "School, Tuition & Childcare",
    "family_baby_toys": "Baby Goods & Toys",
    "family_pets_care": "Pets & Veterinary Care",
    "financial_bank_fees": "Bank Fees & Card Plans",
    "financial_loans_installments": "Loans, Credit & BNPL Installments",
    "financial_insurance_pension": "Life Insurance & Pension Funds",
    "taxes_income_property": "Income & Property Taxes (F24)",
    "taxes_fines_penalties": "Traffic Fines & Penalties",
    "taxes_public_services": "Public Services & Admin Fees",
    "work_courses_training": "Courses & Professional Training",
    "work_software_saas": "Software, AI & Cloud SaaS",
    "work_office_coworking": "Coworking, Office & Shipping",
    "gifts_personal": "Gifts, Flowers & Jewelry",
    "gifts_charity_ngos": "Charity & NGO Donations",
    "vices_tobacco": "Tobacco & Vaping",
    "vices_lottery_betting": "Lottery & Sports Betting",
    "income_salary": "Salary, Pension & Client Invoices",
    "income_refunds_cashback": "Refunds, Returns & Cashback",
    "income_resale_secondhand": "Second-Hand Resale Payouts",
}

TAXONOMY: Dict[str, str] = {
    "food_groceries": (
        "[OUT] Alimentari e Spesa: supermercato, ipermercato, discount, panificio, macelleria, "
        "ortofrutta, generi alimentari (Esselunga, Conad, Coop, Lidl, Carrefour, Eurospin, Hofer, Aldi, Rewe)"
    ),
    "food_restaurants": (
        "[OUT] Ristoranti e Ristorazione: ristorante, trattoria, osteria, pizzeria, sushi, steakhouse, "
        "bistrot, cena fuori (Rossopomodoro, Old Wild West, La Piadineria, Vapiano)"
    ),
    "food_bars_cafes": (
        "[OUT] Bar, Caffetterie e Fast Food: bar, caffè, pasticceria, gelateria, colazione, aperitivo, "
        "paninoteca, fast food (Bar Centrale, Autogrill, McDonald's, Burger King, Starbucks, Pret A Manger)"
    ),
    "food_delivery": (
        "[OUT] Food Delivery: ordini e consegne pasti e spesa a domicilio tramite app "
        "(Deliveroo, Just Eat, Glovo, Uber Eats, Wolt, Lieferando, Thuisbezorgd)"
    ),
    "home_rent_mortgage": (
        "[OUT] Casa Affitto e Mutuo: bonifico canone locazione appartamento, affitto mensile, "
        "rata mutuo prima casa, agenzia immobiliare affitti (Locazione, Rata Mutuo, Vonovia)"
    ),
    "home_energy_gas": (
        "[OUT] Bollette Luce e Gas: fornitura energia elettrica, gas naturale, riscaldamento, "
        "utenze domestiche SDD (Enel Energia, Eni Plenitude, A2A Energia, Edison, Iren, NeN, E.ON, Engie)"
    ),
    "home_water_waste": (
        "[OUT] Acqua e Rifiuti: bolletta servizio idrico, acquedotto, tassa rifiuti TARI, "
        "servizi ambientali comunali (Acquedotto Pugliese, Hera, Veritas, Acea Ato, SMAT, Veolia)"
    ),
    "home_internet_phone": (
        "[OUT] Internet e Telefonia: fibra ottica casa, adsl, ricarica o abbonamento cellulare mobile, "
        "rete fissa (TIM, Vodafone, WindTre, Fastweb, Iliad, PosteMobile, Orange, Telekom)"
    ),
    "home_maintenance_diy": (
        "[OUT] Manutenzione Casa e Fai da Te: bricolage, ferramenta, idraulico, elettricista, "
        "riparazioni domestiche, giardinaggio (Leroy Merlin, Tecnomat, OBI, Bricocenter, Hornbach)"
    ),
    "home_condo_fees": (
        "[OUT] Spese Condominiali: bonifico rata condominio, quota ordinaria stabile, "
        "amministratore condominiale, conguaglio spese comuni (Amministrazioni Condominiali, Condominio, Hausverwaltung)"
    ),
    "transport_fuel_ev": (
        "[OUT] Carburante e Ricarica Elettrica: benzina, gasolio diesel, GPL, metano, "
        "self service 24h, ricarica colonnina auto elettrica EV (Eni, Eni Station, Q8, IP, Tamoil, Conad Self, Tesla Supercharger, Shell)"
    ),
    "transport_public_transit": (
        "[OUT] Trasporto Pubblico: biglietti e abbonamenti treno, alta velocità, metropolitana, "
        "autobus urbani, tram, pullman (Trenitalia, Italo, ATM Milano, ATAC Roma, Trenord, FlixBus, Deutsche Bahn, SNCF)"
    ),
    "transport_toll_parking": (
        "[OUT] Pedaggi e Parcheggi: casello autostradale, canone pedaggi, sosta strisce blu, "
        "garage, parcheggio aeroporto (Telepass, UnipolMove, EasyPark, MooneyGo, Autostrade per l'Italia, ASFINAG)"
    ),
    "transport_ride_sharing": (
        "[OUT] Taxi e Sharing Mobilità: corsa taxi, ride hailing, noleggio monopattino elettrico, "
        "bici o auto in sharing (Uber Trip, FreeNow, itTaxi, Bolt, Lime, Dott, Cooltra, Enjoy)"
    ),
    "transport_vehicle_insurance_tax": (
        "[OUT] Assicurazione Auto, Bollo e Revisione: polizza RCA auto o moto, bollo automobilistico ACI, "
        "revisione periodica e manutenzione veicolo (Prima Assicurazioni, UnipolSai Auto, Genertel, ACI, Carglass)"
    ),
    "shopping_clothing_shoes": (
        "[OUT] Abbigliamento e Calzature: vestiti, scarpe, sneakers, moda, intimo, borse e accessori "
        "(Zara, H&M, Mango, OVS, Zalando, ASOS, Vinted acquisto abiti, Nike, Uniqlo)"
    ),
    "shopping_electronics": (
        "[OUT] Elettronica e Tech: smartphone, computer portatili, tablet, TV, cuffie, elettrodomestici, "
        "hardware (MediaWorld, Unieuro, Euronics, Apple Store, Microsoft Store, Google Store, MediaMarkt)"
    ),
    "shopping_home_furniture": (
        "[OUT] Arredamento e Casa: mobili, divani, decorazioni, stoviglie, tessile casa, biancheria "
        "(IKEA, Zara Home, H&M Home, Mango Home, Maisons du Monde, Mondo Convenienza, Kasanova, JYSK)"
    ),
    "shopping_general_marketplace": (
        "[OUT] E-commerce e Grandi Magazzini: acquisti generici online su marketplace, "
        "department store, articoli vari, usato acquistato (Amazon Mktp, eBay, AliExpress, Temu, Subito.it, Wallapop, Rinascente)"
    ),
    "health_pharmacy": (
        "[OUT] Farmacia e Parafarmacia: medicinali, farmaci da banco, integratori, dispositivi medici "
        "(Farmacia Comunale, LloydsFarmacia, Redcare, Parafarmacia Conad, Parafarmacia Coop, DocMorris)"
    ),
    "health_medical_visits": (
        "[OUT] Visite Mediche e Analisi: visita specialistica, medico di base privato, esami del sangue, "
        "diagnostica, fisioterapia, psicologia (Centro Medico Santagostino, Synlab, Humanitas, Studio Medico, Doctolib)"
    ),
    "health_dentist_optics": (
        "[OUT] Dentista e Ottica: cure odontoiatriche, igiene dentale, ortodonzia, visita oculistica, "
        "occhiali da vista e lenti a contatto (Studio Dentistico, DentalPro, Salmoiraghi & Viganò, GrandVision, Fielmann)"
    ),
    "health_personal_grooming": (
        "[OUT] Cura Persona, Parrucchiere ed Estetica: taglio capelli, barbiere, manicure, centro estetico, "
        "cosmetici e profumeria (Sephora, Douglas, KIKO, Tigotà, Salone Parrucchiere, Barber Shop)"
    ),
    "leisure_streaming_subscriptions": (
        "[OUT] Streaming e Abbonamenti Digitali: streaming video, musica on demand, archiviazione cloud personale, "
        "abbonamenti app store (Netflix, Spotify AB, Disney+, Amazon Prime, Apple.com/bill, Google One, YouTube Premium)"
    ),
    "leisure_cinema_theatre_events": (
        "[OUT] Cinema, Teatro, Concerti ed Eventi: biglietti multisala, spettacoli dal vivo, biglietteria concerti, "
        "stadi, festival (UCI Cinemas, The Space Cinema, TicketOne, Vivaticket, Eventim, Ticketmaster)"
    ),
    "leisure_books_culture": (
        "[OUT] Libri, Stampa e Cultura: libreria, fumetteria, e-book, audiolibri, quotidiani e riviste "
        "(La Feltrinelli, Mondadori Store, Libraccio, IBS, Audible, Kindle, Corriere della Sera)"
    ),
    "leisure_gaming": (
        "[OUT] Gaming e Videogiochi: console, videogiochi digitali o fisici, abbonamenti gaming, crediti in-game "
        "(PlayStation Store, Steam, Nintendo eShop, Xbox Game Pass, GameStop, Epic Games, Twitch)"
    ),
    "sport_gym_memberships": (
        "[OUT] Palestra e Abbonamenti Sportivi: iscrizione centro fitness, piscina, crossfit, yoga, padel, "
        "corsi sportivi (Virgin Active, McFIT, FitActive, Anytime Fitness, Basic-Fit, Playtomic)"
    ),
    "sport_equipment_wear": (
        "[OUT] Attrezzatura e Abbigliamento Sportivo: scarpe da running, biciclette, racchette, "
        "articoli tecnici sportivi (Decathlon, Cisalfa Sport, Maxi Sport, Intersport, Nike, Salomon)"
    ),
    "sport_wellness_spa": (
        "[OUT] Terme, Spa e Benessere: ingresso centro termale, massaggi, sauna, percorsi relax "
        "(QC Terme, Terme di Saturnia, Aquardens, Monticello Spa, Vabali Spa)"
    ),
    "travel_flights": (
        "[OUT] Voli Aerei: biglietti aerei compagnie low cost e di linea, prenotazioni voli "
        "(Ryanair, EasyJet, Wizz Air, ITA Airways, Vueling, Lufthansa, Air France, KLM, eDreams)"
    ),
    "travel_lodging": (
        "[OUT] Alloggi e Hotel: prenotazione albergo, hotel, B&B, ostello, casa vacanze, agriturismo "
        "(Booking.com, Airbnb, Expedia, Marriott, Hilton, Accor Ibis, NH Hotel, Ostello Bello)"
    ),
    "travel_car_rental": (
        "[OUT] Autonoleggio e Camper: noleggio auto vacanza o business, noleggio furgoni e camper "
        "(Sixt, Europcar, Hertz, Avis, Sicily by Car, Locauto, Maggiore, Goldcar)"
    ),
    "travel_attractions_tours": (
        "[OUT] Attrazioni Turistiche e Tour: biglietti musei, visite guidate, parchi divertimento, escursioni "
        "(GetYourGuide, Tiqets, Viator, Musei Vaticani, Uffizi, Louvre, Gardaland, Disneyland)"
    ),
    "family_education_school": (
        "[OUT] Scuola, Asilo e Università: retta asilo nido, mensa scolastica, tasse universitarie, "
        "libri scolastici, istituti paritari (Bocconi, Politecnico, Pago in Rete MIUR, Mensa Scolastica)"
    ),
    "family_baby_toys": (
        "[OUT] Infanzia e Giocattoli: articoli per neonati, passeggini, pannolini, abbigliamento bimbi, giocattoli "
        "(Prénatal, Chicco, Toys Center, Bimbostore, LEGO Store, Smyths Toys, Cybex)"
    ),
    "family_pets_care": (
        "[OUT] Animali Domestici e Veterinario: cibo per cani e gatti, accessori pet, toelettatura, "
        "clinica e visita veterinaria (Arcaplanet, L'Isola dei Tesori, Zooplus, Maxi Zoo, Ambulatorio Veterinario)"
    ),
    "financial_bank_fees": (
        "[OUT] Spese e Canoni Bancari: canone conto corrente, imposta di bollo estratto conto, "
        "commissioni carte e bonifici, piani fintech (Canone Fineco, Revolut Premium, N26 You, Commissione Nexi)"
    ),
    "financial_loans_installments": (
        "[OUT] Prestiti e Rate Finanziarie: rata finanziamento, credito al consumo, paga in 3 rate, "
        "rimborso prestito personale (Findomestic, Agos Ducato, Compass, Scalapay, Klarna, PayPal Pay in 3)"
    ),
    "financial_insurance_pension": (
        "[OUT] Polizze Vita e Fondo Pensione: assicurazione casa o infortuni, polizza vita, "
        "contributo previdenza complementare (Generali Italia, Allianz Vita, Poste Vita, Cometa Fondo Pensione, Moneyfarm)"
    ),
    "taxes_income_property": (
        "[OUT] Imposte, F24 e Tributi: delega F24, versamento IMU, IRPEF, contributi INPS, "
        "riscossione tributi fiscali (Agenzia delle Entrate F24, INPS Contributi, Finanzamt, HMRC)"
    ),
    "taxes_fines_penalties": (
        "[OUT] Multe e Sanzioni: verbale codice della strada, multa ZTL, autovelox, sanzione amministrativa "
        "(Polizia Locale, Polizia Municipale Verbale, Area C Multa, Prefettura, ANTAI)"
    ),
    "taxes_public_services": (
        "[OUT] Servizi Pubblica Amministrazione: bollettino postale, diritti di segreteria comune, "
        "rinnovo passaporto o CIE, marca da bollo, visure ACI (PagoPA, Poste Italiane Bollettino, Questura, CAF)"
    ),
    "work_courses_training": (
        "[OUT] Formazione Professionale e Corsi: corsi online, master, certificazioni tecniche, "
        "lezioni di lingua, bootcamp (Preply, Udemy, Coursera, LinkedIn Learning, Boolean, Start2Impact)"
    ),
    "work_software_saas": (
        "[OUT] Software, SaaS, Cloud e AI: abbonamenti strumenti di lavoro, intelligenza artificiale, hosting, "
        "domini, suite produttività (OpenAI ChatGPT, Anthropic Claude, GitHub, Notion, Figma, Canva, AWS, Google Workspace)"
    ),
    "work_office_coworking": (
        "[OUT] Ufficio, Cancelleria e Coworking: affitto postazione coworking, cartoleria ufficio, spedizioni "
        "(WeWork, Regus, Talent Garden, Buffetti, Lyreco, DHL)"
    ),
    "gifts_personal": (
        "[OUT] Regali, Fiori e Gioielli: regali compleanno o ricorrenze, fiorista, gioielleria, "
        "buoni regalo (Pandora, Stroili, Swarovski, Interflora, Colvin, Smartbox, Thun)"
    ),
    "gifts_charity_ngos": (
        "[OUT] Donazioni e Beneficenza: erogazione liberale ONLUS, sostegno associazioni no-profit, "
        "crowdfunding benefico (Croce Rossa, AIRC, Save the Children, Emergency, Telethon, UNICEF, WWF, GoFundMe)"
    ),
    "vices_tobacco": (
        "[OUT] Tabacchi e Svapo: rivendita tabacchi, sigarette, tabacco riscaldato, sigaretta elettronica e liquidi "
        "(Tabaccheria, Rivendita Tabacchi, IQOS, Puff Store, Svapo Store)"
    ),
    "vices_lottery_betting": (
        "[OUT] Lotterie e Scommesse: gratta e vinci, superenalotto, scommesse sportive, poker e gioco online "
        "(Sisal, Snai, Lottomatica, Eurobet, GoldBet, Bet365)"
    ),
    "income_salary": (
        "[IN] Entrate da Stipendio, Pensione e Lavoro: accredito bonifico stipendio mensile, emolumenti, "
        "accredito pensione INPS, incasso saldo fattura cliente (Accenture Payroll, INPS Pensione, NoiPA, Pagamento da)"
    ),
    "income_refunds_cashback": (
        "[IN] Entrate da Rimborsi e Cashback: storno pagamento carta, rimborso reso ordine e-commerce, "
        "accredito cashback acquisti (Rimborso Amzn Mktp, Storno Zalando Reso, PayPal Refund, Satispay Cashback)"
    ),
    "income_resale_secondhand": (
        "[IN] Entrate da Vendita Usato tra Privati: incasso e payout per oggetti venduti su piattaforme second-hand "
        "(Accredito Vinted Payout, Bonifico Subito.it Vendita, Wallapop Transfer, eBay Managed Payments)"
    ),
}

assert len(MACRO_TO_MICROS) == 15
assert len(ALL_MICROS) == 53
assert set(TAXONOMY.keys()) == set(ALL_MICROS)


# ---------------------------------------------------------------------------
# 2. Data Loading, Pooling & Losses
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl_dataset(path: Path, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("micro_category") in MICRO_TO_IDX:
                records.append(row)
                if max_samples is not None and len(records) >= max_samples:
                    break
    return records


def mean_pool_and_normalize(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = sum_embeddings / sum_mask
    return F.normalize(pooled, p=2, dim=-1)


class PrototypicalCosineLoss(nn.Module):
    """Scaled Prototypical Cosine Cross-Entropy Loss against all K=53 prototypes."""

    def __init__(self, init_scale: float = 22.0, label_smoothing: float = 0.03) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1.0)), dtype=torch.float32))
        self.label_smoothing = float(label_smoothing)

    @property
    def scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale.exp(), min=5.0, max=60.0)

    def forward(self, tx_emb: torch.Tensor, cat_emb: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
        e_tx = F.normalize(tx_emb, p=2, dim=-1)
        e_cat = F.normalize(cat_emb, p=2, dim=-1)
        logits = self.scale * torch.matmul(e_tx, e_cat.T)
        return F.cross_entropy(logits, label_ids, label_smoothing=self.label_smoothing)


class CosFacePrototypicalLoss(nn.Module):
    """Large-Margin Cosine Prototypical Loss (CosFace margin m subtracted from target class)."""

    def __init__(
        self,
        init_scale: float = 24.0,
        margin: float = 0.12,
        label_smoothing: float = 0.02,
    ) -> None:
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1.0)), dtype=torch.float32))
        self.margin = float(margin)
        self.label_smoothing = float(label_smoothing)

    @property
    def scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale.exp(), min=5.0, max=60.0)

    def forward(self, tx_emb: torch.Tensor, cat_emb: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
        e_tx = F.normalize(tx_emb, p=2, dim=-1)
        e_cat = F.normalize(cat_emb, p=2, dim=-1)
        cos = torch.matmul(e_tx, e_cat.T)
        one_hot = F.one_hot(label_ids, num_classes=cos.size(1)).to(cos.dtype)
        logits = self.scale * (cos - one_hot * self.margin)
        return F.cross_entropy(logits, label_ids, label_smoothing=self.label_smoothing)


# ---------------------------------------------------------------------------
# 3. Prune-First Multilingual Vocabulary Pruning (250k -> 30k tokens)
# ---------------------------------------------------------------------------

def _is_relevant_european_token(piece: str) -> bool:
    clean = piece.replace("▁", "").replace("##", "")
    if not clean:
        return True
    for ch in clean:
        if ch.isascii():
            continue
        cat = unicodedata.category(ch)
        if cat.startswith(("P", "S", "N", "Z")):
            continue
        if "LATIN" in unicodedata.name(ch, ""):
            continue
        return False
    return True


def _remap_post_processor_ids(node: Any, old_to_new: Dict[int, int]) -> None:
    if isinstance(node, dict):
        if "ids" in node and isinstance(node["ids"], list):
            node["ids"] = [old_to_new[i] for i in node["ids"] if i in old_to_new]
        if "SpecialToken" in node and isinstance(node["SpecialToken"], dict):
            st = node["SpecialToken"]
            if "id" in st and isinstance(st["id"], int) and st["id"] in old_to_new:
                st["id"] = old_to_new[st["id"]]
        for val in node.values():
            _remap_post_processor_ids(val, old_to_new)
    elif isinstance(node, list):
        for item in node:
            _remap_post_processor_ids(item, old_to_new)


def prune_multilingual_vocab_from_pretrained(
    model_name_or_path: Union[str, Path],
    output_dir: Path,
    train_texts: Sequence[str],
    target_vocab_size: int = 30000,
) -> Path:
    """Prune 250k Unigram vocabulary down to ~30k IT/EN/EU banking tokens BEFORE training."""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    model = AutoModel.from_pretrained(model_name_or_path)

    tok_json = json.loads(tokenizer.backend_tokenizer.to_str())
    model_section = tok_json.get("model", {})
    tok_type = model_section.get("type", "")
    if tok_type != "Unigram" or "vocab" not in model_section:
        print(f"[INFO] Tokenizer type {tok_type!r} non-Unigram: salto pruning.")
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        return output_dir

    vocab_entries: List[List[Any]] = model_section["vocab"]
    orig_vocab_size = len(vocab_entries)
    if target_vocab_size <= 0 or target_vocab_size >= orig_vocab_size:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        return output_dir

    keep_set: Set[int] = set()
    special_ids: List[int] = []
    for sp_id in (
        tokenizer.bos_token_id,
        tokenizer.pad_token_id,
        tokenizer.eos_token_id,
        tokenizer.unk_token_id,
        tokenizer.mask_token_id,
    ):
        if sp_id is not None and 0 <= sp_id < orig_vocab_size and sp_id not in keep_set:
            special_ids.append(sp_id)
            keep_set.add(sp_id)

    for tok_obj in tok_json.get("added_tokens", []):
        tid = tok_obj.get("id")
        if isinstance(tid, int) and 0 <= tid < orig_vocab_size and tid not in keep_set:
            special_ids.append(tid)
            keep_set.add(tid)

    # Corpus tokens strictly from taxonomy/labels + training split (zero val/test leakage)
    seed_texts: List[str] = (
        list(TAXONOMY.values())
        + list(MACRO_LABELS_IT.values())
        + list(MACRO_LABELS_EN.values())
        + list(MICRO_LABELS_IT.values())
        + list(MICRO_LABELS_EN.values())
        + list(train_texts)
        + [
            "[OUT | MICRO] [OUT | SMALL] [OUT | MED] [OUT | LARGE] [OUT | XL]",
            "[IN | MICRO] [IN | SMALL] [IN | MED] [IN | LARGE] [IN | XL]",
            "POS SDD SEPA PAGOPA F24 PAYPAL STRIPE KLARNA SUMUP APPLE PAY GOOGLE PAY SATISPAY",
        ]
    )
    for start in range(0, len(seed_texts), 1024):
        enc = tokenizer(seed_texts[start : start + 1024], add_special_tokens=False)
        for seq in enc["input_ids"]:
            keep_set.update(seq)

    essential_chars = (
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        "àèéìòùáéíóúäöüßñçÀÈÉÌÒÙÁÉÍÓÚÄÖÜÑÇ"
        "€$£*/-.:,|[]#&'\"+%_@() "
    )
    vocab_lookup = {entry[0]: idx for idx, entry in enumerate(vocab_entries)}
    for ch in essential_chars:
        for cand in (ch, f"▁{ch}"):
            if cand in vocab_lookup:
                keep_set.add(vocab_lookup[cand])
    if "▁" in vocab_lookup:
        keep_set.add(vocab_lookup["▁"])

    remaining_candidates: List[Tuple[float, int]] = []
    for idx, entry in enumerate(vocab_entries):
        if idx in keep_set:
            continue
        piece = str(entry[0])
        score = float(entry[1]) if len(entry) > 1 else -10.0
        if _is_relevant_european_token(piece):
            remaining_candidates.append((score, idx))

    remaining_candidates.sort(key=lambda item: (-item[0], item[1]))
    slots_left = max(0, target_vocab_size - len(keep_set))
    for _, idx in remaining_candidates[:slots_left]:
        keep_set.add(idx)

    non_special_sorted = sorted(idx for idx in keep_set if idx not in special_ids)
    keep_ids: List[int] = special_ids + non_special_sorted
    old_to_new: Dict[int, int] = {old_id: new_id for new_id, old_id in enumerate(keep_ids)}

    old_emb = model.get_input_embeddings()
    new_vocab_size = len(keep_ids)
    emb_dim = old_emb.embedding_dim
    new_pad_id = old_to_new.get(tokenizer.pad_token_id, 1)

    new_emb = nn.Embedding(new_vocab_size, emb_dim, padding_idx=new_pad_id)
    with torch.no_grad():
        index_tensor = torch.tensor(keep_ids, dtype=torch.long)
        new_emb.weight.copy_(old_emb.weight.data[index_tensor])
    model.set_input_embeddings(new_emb)

    model.config.vocab_size = new_vocab_size
    if getattr(model.config, "pad_token_id", None) in old_to_new:
        model.config.pad_token_id = old_to_new[model.config.pad_token_id]
    if getattr(model.config, "bos_token_id", None) in old_to_new:
        model.config.bos_token_id = old_to_new[model.config.bos_token_id]
    if getattr(model.config, "eos_token_id", None) in old_to_new:
        model.config.eos_token_id = old_to_new[model.config.eos_token_id]

    model_section["vocab"] = [vocab_entries[old_id] for old_id in keep_ids]
    if "unk_id" in model_section and model_section["unk_id"] in old_to_new:
        model_section["unk_id"] = old_to_new[model_section["unk_id"]]

    for tok_obj in tok_json.get("added_tokens", []):
        if tok_obj.get("id") in old_to_new:
            tok_obj["id"] = old_to_new[tok_obj["id"]]
    if "post_processor" in tok_json:
        _remap_post_processor_ids(tok_json["post_processor"], old_to_new)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)

    pruned_tok_json = output_dir / "tokenizer.json"
    pruned_tok_json.write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")

    pruned_tok = PreTrainedTokenizerFast(
        tokenizer_file=str(pruned_tok_json),
        bos_token=tokenizer.bos_token or "<s>",
        eos_token=tokenizer.eos_token or "</s>",
        unk_token=tokenizer.unk_token or "<unk>",
        pad_token=tokenizer.pad_token or "<pad>",
        mask_token=tokenizer.mask_token or "<mask>",
    )
    pruned_tok.save_pretrained(output_dir)

    reloaded = AutoTokenizer.from_pretrained(output_dir, use_fast=True)
    probe = "[OUT | MED] PAGAMENTO POS CARTA *1234 PRESSO ESSELUNGA MILANO"
    ids = reloaded.encode(probe)
    assert all(0 <= tid < new_vocab_size for tid in ids), "Token ID out of bounds after pruning!"
    print(
        f"[Prune-First] {orig_vocab_size:,} -> {new_vocab_size:,} token "
        f"(params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M) | round-trip OK"
    )
    return output_dir


# ---------------------------------------------------------------------------
# 4. Evaluation & Fine-Tuning Loop
# ---------------------------------------------------------------------------

def evaluate_pytorch(
    encoder: Any,
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    category_texts: Sequence[str],
    device: torch.device,
    batch_size: int = 256,
    max_length: int = 64,
) -> Dict[str, float]:
    use_amp = device.type == "cuda"
    encoder.eval()
    cat_inputs = tokenizer(
        list(category_texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    cat_inputs = {k: v.to(device) for k, v in cat_inputs.items()}

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        cat_out = encoder(**cat_inputs)
        e_cat = mean_pool_and_normalize(cat_out.last_hidden_state, cat_inputs["attention_mask"]).float()

    top1_ok = 0
    top3_ok = 0
    macro_ok = 0
    seen_total = 0
    seen_ok = 0
    unseen_total = 0
    unseen_ok = 0
    total = len(records)
    t0 = time.perf_counter()

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
        for start in range(0, total, batch_size):
            batch = records[start : start + batch_size]
            texts = [str(r["text"]) for r in batch]
            gold_indices = [MICRO_TO_IDX[str(r["micro_category"])] for r in batch]
            gold_macros = [MICRO_TO_MACRO[str(r["micro_category"])] for r in batch]
            regimes = [str(r.get("eval_regime", "all")) for r in batch]

            tx_inputs = tokenizer(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            tx_inputs = {k: v.to(device) for k, v in tx_inputs.items()}
            tx_out = encoder(**tx_inputs)
            e_tx = mean_pool_and_normalize(tx_out.last_hidden_state, tx_inputs["attention_mask"]).float()
            sims = torch.matmul(e_tx, e_cat.T)
            top3 = torch.topk(sims, k=3, dim=-1).indices.cpu().tolist()

            for i, preds in enumerate(top3):
                g_idx = gold_indices[i]
                hit1 = preds[0] == g_idx
                top1_ok += int(hit1)
                top3_ok += int(g_idx in preds)
                macro_ok += int(MICRO_TO_MACRO[ALL_MICROS[preds[0]]] == gold_macros[i])
                if regimes[i] == "seen_brand":
                    seen_total += 1
                    seen_ok += int(hit1)
                elif regimes[i] == "unseen_entity":
                    unseen_total += 1
                    unseen_ok += int(hit1)

    elapsed = max(time.perf_counter() - t0, 1e-6)
    return {
        "micro_top1": top1_ok / max(total, 1),
        "micro_top3": top3_ok / max(total, 1),
        "macro_top1": macro_ok / max(total, 1),
        "seen_top1": (seen_ok / seen_total) if seen_total > 0 else 0.0,
        "unseen_top1": (unseen_ok / unseen_total) if unseen_total > 0 else 0.0,
        "elapsed_sec": elapsed,
        "tx_per_sec": total / elapsed,
    }


def train_model(
    exp_name: str,
    model_name: str,
    loss_type: str,
    train_path: Path,
    val_path: Path,
    test_path: Optional[Path],
    output_dir: Path,
    epochs: int = 5,
    batch_size: int = 256,
    grad_accum: int = 1,
    lr: float = 3e-5,
    max_length: int = 64,
    prune_vocab: int = 30000,
    init_scale: float = 22.0,
    cosface_margin: float = 0.12,
    label_smoothing: float = 0.03,
) -> Tuple[Path, List[Dict[str, Any]], Dict[str, float]]:
    train_records = load_jsonl_dataset(train_path)
    val_records = load_jsonl_dataset(val_path)
    print(f"[{exp_name}] Dataset caricato: train={len(train_records):,}, val={len(val_records):,}")

    pruned_init_dir = output_dir / "pruned_init"
    if prune_vocab > 0:
        init_source = prune_multilingual_vocab_from_pretrained(
            model_name_or_path=model_name,
            output_dir=pruned_init_dir,
            train_texts=[str(r["text"]) for r in train_records],
            target_vocab_size=prune_vocab,
        )
    else:
        init_source = Path(model_name)

    class _TxDataset(Dataset):
        def __init__(self, rows: Sequence[Dict[str, Any]]) -> None:
            self.rows = list(rows)

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> Tuple[str, int]:
            r = self.rows[idx]
            return str(r["text"]), MICRO_TO_IDX[str(r["micro_category"])]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    tokenizer = AutoTokenizer.from_pretrained(init_source, use_fast=True)
    encoder = AutoModel.from_pretrained(init_source).to(device)

    if loss_type == "cosface":
        criterion: nn.Module = CosFacePrototypicalLoss(
            init_scale=max(init_scale, 24.0), margin=cosface_margin, label_smoothing=min(label_smoothing, 0.02)
        ).to(device)
    else:
        criterion = PrototypicalCosineLoss(
            init_scale=init_scale, label_smoothing=label_smoothing
        ).to(device)

    category_texts = [TAXONOMY[m] for m in ALL_MICROS]
    cat_tokens = tokenizer(
        category_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    cat_tokens = {k: v.to(device) for k, v in cat_tokens.items()}

    def _collate(batch: List[Tuple[str, int]]) -> Tuple[Dict[str, Any], torch.Tensor]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts), padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        return enc, torch.tensor(labels, dtype=torch.long)

    train_loader = DataLoader(
        _TxDataset(train_records),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=_collate,
        pin_memory=use_amp,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_opt_steps = steps_per_epoch * epochs
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(criterion.parameters()),
        lr=lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, int(0.08 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_ckpt_dir = output_dir / "best_ckpt"
    best_ckpt_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []

    print(
        f"[{exp_name}] Start training on {device} (AMP={use_amp}) | model={model_name} | "
        f"loss={loss_type} | epochs={epochs} | batch={batch_size}x{grad_accum} | lr={lr}"
    )

    for epoch in range(1, epochs + 1):
        encoder.train()
        running_loss = 0.0
        t_ep = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for step, (tx_enc, label_ids) in enumerate(train_loader, start=1):
            tx_enc = {k: v.to(device, non_blocking=use_amp) for k, v in tx_enc.items()}
            label_ids = label_ids.to(device, non_blocking=use_amp)

            with torch.amp.autocast("cuda", enabled=use_amp):
                tx_out = encoder(**tx_enc)
                e_tx = mean_pool_and_normalize(tx_out.last_hidden_state, tx_enc["attention_mask"])

                cat_out = encoder(**cat_tokens)
                e_cat = mean_pool_and_normalize(cat_out.last_hidden_state, cat_tokens["attention_mask"])

                raw_loss = criterion(e_tx, e_cat, label_ids)
                loss = raw_loss / max(1, grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 100 == 0 or step == len(train_loader):
                print(
                    f"  [{exp_name} Ep {epoch}/{epochs}] step {step}/{len(train_loader)} "
                    f"| loss={running_loss / step:.4f} | scale={float(criterion.scale.item()):.2f}"
                )

        val_metrics = evaluate_pytorch(
            encoder=encoder,
            tokenizer=tokenizer,
            records=val_records,
            category_texts=category_texts,
            device=device,
            batch_size=max(128, batch_size),
            max_length=max_length,
        )
        ep_sec = time.perf_counter() - t_ep
        avg_train_loss = running_loss / max(1, len(train_loader))
        ep_row = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 5),
            "val_micro_top1": round(val_metrics["micro_top1"], 5),
            "val_micro_top3": round(val_metrics["micro_top3"], 5),
            "val_macro_top1": round(val_metrics["macro_top1"], 5),
            "val_seen_top1": round(val_metrics["seen_top1"], 5),
            "val_unseen_top1": round(val_metrics["unseen_top1"], 5),
            "scale": round(float(criterion.scale.item()), 3),
            "elapsed_sec": round(ep_sec, 2),
        }
        history.append(ep_row)
        print(
            f"[{exp_name} Ep {epoch}] time={ep_sec:.1f}s | loss={avg_train_loss:.4f} | "
            f"val_micro={val_metrics['micro_top1']*100:.2f}% (seen={val_metrics['seen_top1']*100:.2f}%, "
            f"unseen={val_metrics['unseen_top1']*100:.2f}%) | val_macro={val_metrics['macro_top1']*100:.2f}%"
        )

        if val_metrics["micro_top1"] >= best_val_acc:
            best_val_acc = val_metrics["micro_top1"]
            encoder.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)

    test_metrics_fp32: Dict[str, float] = {}
    if test_path is not None and test_path.exists():
        test_records = load_jsonl_dataset(test_path)
        best_encoder = AutoModel.from_pretrained(best_ckpt_dir).to(device)
        test_metrics_fp32 = evaluate_pytorch(
            encoder=best_encoder,
            tokenizer=tokenizer,
            records=test_records,
            category_texts=category_texts,
            device=device,
            batch_size=max(128, batch_size),
            max_length=max_length,
        )
        print(
            f"[{exp_name} PyTorch FP32 Test ({len(test_records):,} rows)] "
            f"micro_top1={test_metrics_fp32['micro_top1']*100:.2f}% | "
            f"seen={test_metrics_fp32['seen_top1']*100:.2f}% | "
            f"unseen={test_metrics_fp32['unseen_top1']*100:.2f}% | "
            f"macro={test_metrics_fp32['macro_top1']*100:.2f}%"
        )

    return best_ckpt_dir, history, test_metrics_fp32


# ---------------------------------------------------------------------------
# 5. ONNX FP32 Export & Validation-Driven Dynamic INT8 Quantization
# ---------------------------------------------------------------------------

def _export_fp32_onnx_graph(wrapper: nn.Module, tokenizer: Any, fp32_path: Path, max_length: int) -> None:
    dummy_texts = [
        "[OUT | MED] POS ESSELUNGA MILANO",
        "[IN | XL] ACCREDITO STIPENDIO MENSILE ACME SRL",
    ]
    dummy = tokenizer(dummy_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    export_kwargs: Dict[str, Any] = {
        "input_names": ["input_ids", "attention_mask"],
        "output_names": ["last_hidden_state"],
        "dynamic_axes": {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "last_hidden_state": {0: "batch", 1: "seq"},
        },
        "opset_version": 14,
        "do_constant_folding": True,
    }
    try:
        ts_kwargs = dict(export_kwargs)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            ts_kwargs["dynamo"] = False
        torch.onnx.export(wrapper, (dummy["input_ids"], dummy["attention_mask"]), str(fp32_path), **ts_kwargs)
    except Exception:
        torch.onnx.export(
            wrapper,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes=export_kwargs["dynamic_axes"],
            opset_version=18,
            dynamo=True,
        )

    ext_data = Path(f"{fp32_path}.data")
    if ext_data.exists():
        import onnx

        onnx_model = onnx.load(str(fp32_path), load_external_data=True)
        onnx.save_model(onnx_model, str(fp32_path), save_as_external_data=False)
        ext_data.unlink(missing_ok=True)


def _onnx_encode(session: Any, tokenizer: Any, texts: Sequence[str], max_length: int = 64, batch_size: int = 128) -> np.ndarray:
    input_names = {i.name for i in session.get_inputs()}
    vecs = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="np")
        feed = {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        }
        if "token_type_ids" in input_names and "token_type_ids" in enc:
            feed["token_type_ids"] = enc["token_type_ids"].astype(np.int64)
        last_hidden = session.run(None, feed)[0]
        mask = np.expand_dims(feed["attention_mask"].astype(np.float32), axis=-1)
        pooled = (last_hidden * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        vecs.append((pooled / norms).astype(np.float32))
    return np.vstack(vecs)


def export_onnx_and_select_int8(
    exp_name: str,
    model_name: str,
    loss_type: str,
    ckpt_dir: Path,
    onnx_dir: Path,
    val_records: Sequence[Dict[str, Any]],
    max_length: int = 64,
    val_slice_size: int = 1000,
) -> Dict[str, Any]:
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    onnx_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = onnx_dir / "model.onnx"
    int8_path = onnx_dir / "model_quantized_int8.onnx"
    for p in (fp32_path, Path(f"{fp32_path}.data"), int8_path, Path(f"{int8_path}.data")):
        p.unlink(missing_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    try:
        backbone = AutoModel.from_pretrained(ckpt_dir, attn_implementation="eager")
    except TypeError:
        backbone = AutoModel.from_pretrained(ckpt_dir)
    backbone = backbone.cpu().eval()

    class _Wrapper(nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.backbone = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state

    wrapper = _Wrapper(backbone).cpu().eval()
    _export_fp32_onnx_graph(wrapper, tokenizer, fp32_path, max_length=max_length)
    tokenizer.save_pretrained(onnx_dir)

    val_slice = list(val_records[:val_slice_size])
    val_texts = [str(r["text"]) for r in val_slice]
    val_gold = np.array([MICRO_TO_IDX[str(r["micro_category"])] for r in val_slice], dtype=np.int64)
    cat_texts = [TAXONOMY[m] for m in ALL_MICROS]

    # Measure FP32 ONNX baseline on val_slice
    fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    fp32_proto = _onnx_encode(fp32_sess, tokenizer, cat_texts, max_length=max_length)
    fp32_vecs = _onnx_encode(fp32_sess, tokenizer, val_texts, max_length=max_length)
    fp32_acc = float(np.mean(np.argmax(fp32_vecs @ fp32_proto.T, axis=1) == val_gold))
    del fp32_sess
    print(f"[{exp_name}] ONNX FP32 ({fp32_path.stat().st_size / (1024*1024):.2f} MB) val_{len(val_slice)} acc={fp32_acc*100:.2f}%")

    # Test compact INT8 quantization strategies (preserving <=36MB target via embedding quantization)
    strategies = [
        ("QUInt8_all", QuantType.QUInt8, None),
        ("QInt8_all", QuantType.QInt8, None),
        ("QInt8_matmul_gemm", QuantType.QInt8, ["MatMul", "Gemm"]),
    ]

    candidates_eval: List[Dict[str, Any]] = []
    best_cand_path: Optional[Path] = None
    best_cand_score: float = -1.0
    best_strat_name: Optional[str] = None
    best_proto: Optional[np.ndarray] = None

    for strat_name, wtype, op_types in strategies:
        cand_file = onnx_dir / f"_cand_{strat_name}.onnx"
        cand_file.unlink(missing_ok=True)
        try:
            q_kwargs: Dict[str, Any] = {
                "model_input": str(fp32_path),
                "model_output": str(cand_file),
                "weight_type": wtype,
            }
            if op_types is not None:
                q_kwargs["op_types_to_quantize"] = op_types
            quantize_dynamic(**q_kwargs)

            sess = ort.InferenceSession(str(cand_file), providers=["CPUExecutionProvider"])
            proto = _onnx_encode(sess, tokenizer, cat_texts, max_length=max_length)
            vecs = _onnx_encode(sess, tokenizer, val_texts, max_length=max_length)
            acc = float(np.mean(np.argmax(vecs @ proto.T, axis=1) == val_gold))
            cos_vs_fp32 = float(np.mean(np.sum(vecs * fp32_vecs, axis=1)))
            size_mb = cand_file.stat().st_size / (1024 * 1024)
            del sess

            print(
                f"  -> {strat_name:<18}: size={size_mb:5.2f} MB | val_{len(val_slice)}={acc*100:.2f}% "
                f"(delta={(acc - fp32_acc)*100:+.2f}%) | mean_cos_fp32={cos_vs_fp32:.4f}"
            )
            candidates_eval.append({
                "strategy": strat_name,
                "size_mb": round(size_mb, 3),
                "val_acc": round(acc, 5),
                "delta_vs_fp32": round(acc - fp32_acc, 5),
                "mean_cos_vs_fp32": round(cos_vs_fp32, 5),
            })

            # Prefer compact models (<=38MB) unless drop > 1.5%
            compact_bonus = 0.015 if size_mb <= 38.0 else 0.0
            selection_score = acc + compact_bonus
            if cos_vs_fp32 >= 0.94 and selection_score > best_cand_score:
                best_cand_score = selection_score
                best_cand_path = cand_file
                best_strat_name = strat_name
                best_proto = proto
        except Exception as exc:
            print(f"  -> {strat_name} FAILED: {type(exc).__name__}: {exc}")
            cand_file.unlink(missing_ok=True)

    if best_cand_path is None or best_strat_name is None or best_proto is None:
        raise RuntimeError("Nessuna strategia di quantizzazione ONNX INT8 valida trovata!")

    shutil.move(str(best_cand_path), str(int8_path))
    for left in onnx_dir.glob("_cand_*.onnx"):
        left.unlink(missing_ok=True)

    # Remove bulky FP32 model.onnx once validated so bundle stays light (~34 MB)
    fp32_path.unlink(missing_ok=True)

    meta = {
        "version": "1.0.0",
        "exp_name": exp_name,
        "backbone": model_name,
        "loss_type": loss_type,
        "quantization_strategy": best_strat_name,
        "micro_ids": ALL_MICROS,
        "micro_to_macro": MICRO_TO_MACRO,
        "macro_labels_it": MACRO_LABELS_IT,
        "macro_labels_en": MACRO_LABELS_EN,
        "micro_labels_it": MICRO_LABELS_IT,
        "micro_labels_en": MICRO_LABELS_EN,
        "category_embeddings": {m: best_proto[i].tolist() for i, m in enumerate(ALL_MICROS)},
    }
    meta_path = onnx_dir / "taxonomy_embeddings.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    return {
        "fp32_val_acc": round(fp32_acc, 5),
        "selected_strategy": best_strat_name,
        "int8_size_mb": round(int8_path.stat().st_size / (1024 * 1024), 3),
        "quant_candidates": candidates_eval,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train & export v1.0 Expense Categorizer ONNX INT8.")
    parser.add_argument("--exp-name", default="exp_a_minilm_ce")
    parser.add_argument("--model-name", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--loss-type", choices=["ce", "cosface"], default="ce")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--prune-vocab", type=int, default=30000)
    parser.add_argument("--cosface-margin", type=float, default=0.12)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--init-scale", type=float, default=22.0)
    parser.add_argument("--train-file", type=Path, default=Path("data/train_dataset.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("data/val_dataset.jsonl"))
    parser.add_argument("--test-file", type=Path, default=Path("data/test_dataset.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/experiments/exp_a_minilm_ce"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-checkpoints", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    t0 = time.perf_counter()
    best_ckpt, history, test_fp32 = train_model(
        exp_name=args.exp_name,
        model_name=args.model_name,
        loss_type=args.loss_type,
        train_path=args.train_file,
        val_path=args.val_file,
        test_path=args.test_file,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_length=args.max_length,
        prune_vocab=args.prune_vocab,
        init_scale=args.init_scale,
        cosface_margin=args.cosface_margin,
        label_smoothing=args.label_smoothing,
    )

    val_records = load_jsonl_dataset(args.val_file)
    onnx_dir = args.output_dir / "onnx_int8"
    export_summary = export_onnx_and_select_int8(
        exp_name=args.exp_name,
        model_name=args.model_name,
        loss_type=args.loss_type,
        ckpt_dir=best_ckpt,
        onnx_dir=onnx_dir,
        val_records=val_records,
        max_length=args.max_length,
    )

    summary_payload = {
        "exp_name": args.exp_name,
        "model_name": args.model_name,
        "loss_type": args.loss_type,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "prune_vocab": args.prune_vocab,
        "total_time_sec": round(time.perf_counter() - t0, 2),
        "history": history,
        "test_fp32": test_fp32,
        "export_summary": export_summary,
    }
    (args.output_dir / "training_history.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if not args.keep_checkpoints:
        shutil.rmtree(args.output_dir / "pruned_init", ignore_errors=True)
        shutil.rmtree(args.output_dir / "best_ckpt", ignore_errors=True)

    print(f"[{args.exp_name}] Pipeline completata in {summary_payload['total_time_sec']:.1f}s -> {onnx_dir}")


if __name__ == "__main__":
    main()
