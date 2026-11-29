"""Canonical 15 Macro x 53 Micro personal-finance taxonomy (IT & EN)."""

from __future__ import annotations

from typing import Dict, List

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
    micro: macro for macro, micros in MACRO_TO_MICROS.items() for micro in micros
}

ALL_MICROS: List[str] = list(MICRO_TO_MACRO.keys())
MICRO_TO_IDX: Dict[str, int] = {micro: idx for idx, micro in enumerate(ALL_MICROS)}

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


def get_macro_label(macro_id: str, lang: str = "it") -> str:
    """Return human-readable Macro label in Italian or English."""
    labels = MACRO_LABELS_EN if lang.lower().startswith("en") else MACRO_LABELS_IT
    return labels.get(macro_id, macro_id)


def get_micro_label(micro_id: str, lang: str = "it") -> str:
    """Return human-readable Micro label in Italian or English."""
    labels = MICRO_LABELS_EN if lang.lower().startswith("en") else MICRO_LABELS_IT
    return labels.get(micro_id, micro_id)


assert len(MACRO_TO_MICROS) == 15
assert len(ALL_MICROS) == 53
assert set(TAXONOMY.keys()) == set(ALL_MICROS)
assert set(MACRO_LABELS_IT.keys()) == set(MACRO_TO_MICROS.keys())
assert set(MACRO_LABELS_EN.keys()) == set(MACRO_TO_MICROS.keys())
assert set(MICRO_LABELS_IT.keys()) == set(ALL_MICROS)
assert set(MICRO_LABELS_EN.keys()) == set(ALL_MICROS)
