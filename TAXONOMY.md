# Tassonomia Standard per Personal Finance (15 Macro x 53 Micro)

Tassonomia gerarchica a due livelli (**Macro $\rightarrow$ Micro**) derivata dagli standard bancari internazionali (**Plaid Personal Finance Categories - PFC** e **ISO 20022**), ottimizzata per il mercato italiano ed europeo (15 Macro-categorie e 53 Micro-categorie).

---

## 1. Principi Architetturali

1. **Evitare l'affaticamento cognitivo (Hick's Law)**: 53 categorie piatte confondono l'utente nell'interfaccia grafica. Una lista compatta di **15 Macro-categorie** è immediatamente memorizzabile e navigabile.
2. **Supporto bivalente (Minimalista vs Analitico)**:
   - **Utente Minimalista**: traccia solo le Macro (es. *Alimentari & Spesa*) o un sottoinsieme ridotto di categorie abilitate.
   - **Utente Analitico**: scende nel dettaglio della Micro (es. *Supermercato* vs *Ristoranti* vs *Delivery*).
3. **Predizione Fine-Grained**: Il modello AI classifica sempre al livello **Micro** (la foglia più profonda tra le 53 classi). L'app gestisce il rollup automatico alla Macro o l'eventuale suggerimento di categorie mancanti tramite Dual-Scope Inference (Sezione 3).
4. **Isolamento di Canali di Pagamento, Giroconti Interni & Investimenti**: Bonifici interni tra propri conti, giroconti, prelievi contante e movimentazioni di investimento/risparmio **non fanno parte della tassonomia di consumo** (assenza delle macro *Investimenti* e *Giroconti interni*), perché già gestiti nativamente a livello di liquidità e patrimonio nell'app per evitare doppi conteggi nel budget.

---

## 2. La Mappa Completa delle Categorie (15 Macro x 53 Micro)

### 1. Alimentari & Spesa (`food_dining`) [4]
- `food_groceries`: Supermercato, ipermercato, alimentari, panificio, macelleria, discount (es. *Esselunga, Conad, Coop, Lidl, Carrefour*).
- `food_restaurants`: Ristoranti, trattorie, pizzerie, sushi (es. *Osteria da Mario, Rossopomodoro*).
- `food_bars_cafes`: Bar, caffetterie, pasticcerie, fast food (es. *McDonald's, Starbucks, Burger King, Bar Centrale*).
- `food_delivery`: Piattaforme di consegna pasti a domicilio (es. *Deliveroo, Just Eat, Glovo, Uber Eats*).

### 2. Casa & Utenze (`home_utilities`) [6]
- `home_rent_mortgage`: Canone di affitto o rata del mutuo prima casa.
- `home_energy_gas`: Bollette luce, gas, riscaldamento, pellet (es. *Enel Energia, Eni Plenitude, NeN, A2A, Edison*).
- `home_water_waste`: Bollette acqua, consorzi di bonifica, TARI / tassa rifiuti (es. *Hera, Acquedotto Pugliese, Veritas*).
- `home_internet_phone`: Fibra ottica, canone internet casa, telefonia fissa e mobile (es. *TIM, Vodafone, Iliad, Fastweb, WindTre*).
- `home_maintenance_diy`: Bricolage, ferramenta, idraulico, riparazioni domestiche (es. *Leroy Merlin, Bricocenter, OBI*).
- `home_condo_fees`: Spese condominiali, amministratore di condominio, rate condominio (es. *Condominio Via Roma, Amministrazione Stabili*).

### 3. Trasporti & Mobilità (`transport_mobility`) [5]
- `transport_fuel_ev`: Carburante benzina/diesel, ricarica colonnine elettriche, GPL/metano (es. *Eni Station, Q8, IP, Tamoil, Tesla Supercharger, Enel X Way*).
- `transport_public_transit`: Biglietti e abbonamenti metro, bus urbani, tram, treni regionali e alta velocità (es. *Trenitalia, Italo, ATM Milano, ATAC Roma*).
- `transport_toll_parking`: Pedaggi autostradali, parcheggi, strisce blu (es. *Telepass, EasyPark, Autostrade per l'Italia, MooneyGo*).
- `transport_ride_sharing`: Taxi, noleggio monopattini, scooter sharing, ride hailing (es. *Uber, FreeNow, Lime, Dott, Cooltra*).
- `transport_vehicle_insurance_tax`: Assicurazione RCA auto/moto, bollo auto, revisione ministeriale (es. *Prima Assicurazioni, UnipolSai, Genertel, ACI*).

### 4. Shopping & Beni di Consumo (`shopping_goods`) [4]
- `shopping_clothing_shoes`: Abbigliamento, calzature, accessori moda (es. *Zara, H&M, Nike, Zalando, ASOS*).
- `shopping_electronics`: Smartphone, computer, accessori tech, elettrodomestici (es. *MediaWorld, Unieuro, Apple Store, Euronics*).
- `shopping_home_furniture`: Arredamento, decorazioni per la casa, tessili (es. *IKEA, Maison du Monde, Jysk*).
- `shopping_general_marketplace`: Acquisti generici su piattaforme e-commerce e grandi magazzini (es. *Amazon, AliExpress, Rinascente*).

### 5. Salute, Cura & Igiene (`health_personal_care`) [4]
- `health_pharmacy`: Farmacie, parafarmacie, acquisto farmaci da banco (es. *Farmacia Comunale, Redcare, Farmasave*).
- `health_medical_visits`: Visite specialistiche, esami del sangue, fisioterapia, analisi (es. *Synlab, Humanitas, Centro Medico Santagostino*).
- `health_dentist_optics`: Cure dentistiche, visite oculistiche, occhiali da vista e lenti (es. *DentalPro, GrandVision, Salmoiraghi & Viganò*).
- `health_personal_grooming`: Parrucchiere, barbiere, centro estetico, cosmetica e profumeria (es. *Sephora, Douglas, Salone di bellezza*).

### 6. Svago, Cultura & Media (`leisure_entertainment`) [4]
- `leisure_streaming_subscriptions`: Servizi di streaming video e musica (es. *Netflix, Spotify, Disney+, YouTube Premium, Prime Video*).
- `leisure_cinema_theatre_events`: Biglietti per cinema, concerti, spettacoli teatrali, eventi (es. *The Space Cinema, UCI Cinemas, TicketOne, Vivaticket*).
- `leisure_books_culture`: Libri, fumetti, quotidiani, riviste, audiolibri (es. *La Feltrinelli, Mondadori, Audible, Kindle*).
- `leisure_gaming`: Videogiochi, console, crediti e abbonamenti in-game (es. *PlayStation Store, Steam, Nintendo eShop, Xbox Game Pass*).

### 7. Sport & Fitness (`sport_fitness`) [3]
- `sport_gym_memberships`: Abbonamento palestra, lezioni di nuoto, yoga, pilates, padel (es. *Virgin Active, McFIT, FitActive, club sportivo*).
- `sport_equipment_wear`: Abbigliamento tecnico sportivo, scarpe da running, attrezzi (es. *Decathlon, Cisalfa Sport*).
- `sport_wellness_spa`: Terme, centri benessere, massaggi rigeneranti (es. *QC Terme, Spa resort*).

### 8. Viaggi & Vacanze (`travel_vacation`) [4]
- `travel_flights`: Voli di linea e low cost (es. *Ryanair, EasyJet, Wizz Air, ITA Airways*).
- `travel_lodging`: Hotel, b&b, ostelli, appartamenti turistici (es. *Booking.com, Airbnb, Expedia*).
- `travel_car_rental`: Noleggio vetture e camper (es. *Sixt, Europcar, Hertz, Sicily by Car*).
- `travel_attractions_tours`: Tour guidati, ingressi a musei e monumenti esteri o locali (es. *GetYourGuide, Tiqets, Musei Vaticani*).

### 9. Famiglia, Infanzia & Animali (`family_pets`) [3]
- `family_education_school`: Tasse scolastiche, asilo nido, mensa scolastica, libri scolastici.
- `family_baby_toys`: Abbigliamento neonati, pannolini, giochi per bambini (es. *Prénatal, Chicco, Toys Center*).
- `family_pets_care`: Alimenti per animali, accessori, toelettatura e visite veterinarie (es. *Arcaplanet, Zooplus, Ambulatorio Veterinario*).

### 10. Spese Bancarie, Finanziarie & Assicurative (`financial_banking`) [3]
- `financial_bank_fees`: Canoni mensili conti correnti e carte, commissioni bonifici/prelievi, imposta di bollo e interessi su fidi (es. *Revolut Premium, Canone Fineco, Fee Carta, Bollo E/C*).
- `financial_loans_installments`: Rate prestiti personali, finanziamenti, piani rateali e Buy Now Pay Later (es. *Findomestic, Agos, Compass, Cofidis, Klarna, Scalapay, PayPal Rate*).
- `financial_insurance_pension`: Polizze assicurative non-auto (vita, casa, salute, infortuni) e Previdenza Complementare / Fondi Pensione (es. *Generali, UnipolSai, Allianz, Sara, Metasalute, Amundi SecondaPensione, Fon.Te, Cometa*).

### 11. Tasse & Pubblica Amministrazione (`taxes_government`) [3]
- `taxes_income_property`: Versamenti F24, IMU, IRPEF, imposte sul reddito (es. *Agenzia delle Entrate, F24*).
- `taxes_fines_penalties`: Multe stradali, sanzioni amministrative, interessi di mora (es. *Polizia Municipale, Comune*).
- `taxes_public_services`: CAF, Patronato, Commercialista (730/ISEE), PagoPA, diritti di segreteria, rilascio documenti, bollo telematico e pratiche amministrative (es. *PagoPA, ACI, CAF ACLI, Commercialista, Poste Italiane bollettini*).

### 12. Lavoro, Formazione & Produttività (`work_education_tech`) [3]
- `work_courses_training`: Corsi professionali, master, certificazioni (es. *Udemy, Coursera, Masterclass*).
- `work_software_saas`: Abbonamenti a strumenti di lavoro, AI, domini, cloud (es. *OpenAI ChatGPT, GitHub, Google Workspace, Canva, Notion*).
- `work_office_coworking`: Spazi di coworking, cancelleria e materiale da ufficio (es. *Talent Garden, Regus, Buffetti*).

### 13. Regali, Ricorrenze & Donazioni (`gifts_donations`) [2]
- `gifts_personal`: Regali per compleanni, matrimoni, fiori, gioielli (es. *Pandora, Stroili, Interflora*).
- `gifts_charity_ngos`: Donazioni ad enti no-profit e campagne benefiche (es. *Croce Rossa, Medici Senza Frontiere, AIRC, GoFundMe*).

### 14. Vizi & Tabacchi (`personal_vices`) [2]
- `vices_tobacco`: Tabacchi, sigarette elettroniche, liquidi svapo (es. *Tabaccaio, Svapo Store*).
- `vices_lottery_betting`: Gratta e vinci, lotterie, scommesse sportive, giochi online (es. *Sisal, Snai, Lottomatica*).

### 15. Entrate & Rimborsi (`income_inflow`) [3]
- `income_salary`: Stipendio, parcella, pensione, fattura cliente incassata.
- `income_refunds_cashback`: Rimborsi su resi merce, cashback acquisti (es. *Reso Amazon, Satispay Cashback*).
- `income_resale_secondhand`: Vendite tra privati (es. *Vinted, Subito.it, Wallapop*).

---

## 3. Gestione Categorie Mancanti nell'Utente (Dual-Scope Inference) & Continual Learning Locale

Nella pratica reale, raramente un utente abilita subito tutte le 15 Macro / 53 Micro-categorie: spesso parte da un profilo essenziale (es. 5-8 categorie personali). Se il classificatore forzasse ogni transazione dentro il sottoinsieme attivo dell'utente, una spesa esterna (es. un biglietto aereo o una rata condominiale) verrebbe assegnata erroneamente alla categoria più vicina disponibile, inquinando il budget.

Per risolvere il problema interamente on-device, l'inferenza adotta un'architettura **Dual-Scope** combinata con una **Memoria Continua Locale a 2 Livelli**.

### 3.1 Formato di Input Arricchito: `[DIR | BUCKET] <RAW_STRING>`

Prima di essere tokenizzata, ogni transazione bancaria viene arricchita con due metadati strutturali disponibili in qualsiasi estratto conto (CSV/OFX/PDF):

```text
[DIR | BUCKET] <RAW_STRING>
```

- **`DIR`** $\in \{\text{OUT}, \text{IN}\}$: indica il segno del movimento (`OUT` per addebiti/uscite, `IN` per accrediti/entrate). Permette al modello di separare nettamente acquisti e rimborsi dallo stesso merchant (es. `[OUT | MED] AMZN MKTP IT*8821` $\rightarrow$ `shopping_general_marketplace` vs `[IN | MED] AMZN MKTP IT*8821` $\rightarrow$ `income_refunds_cashback`).
- **`BUCKET`** $\in \{\text{MICRO}, \text{SMALL}, \text{MED}, \text{LARGE}, \text{XL}\}$: fascia logaritmica di importo in valore assoluto:
  - `MICRO`: $< 5\text{ €}$ (es. caffè al bar, parcheggio breve, fee bancaria)
  - `SMALL`: $5\text{–}25\text{ €}$ (es. pranzo veloce, streaming, taxi urbano, farmacia)
  - `MED`: $25\text{–}120\text{ €}$ (es. spesa settimanale, rifornimento, ristorante, bolletta telefono)
  - `LARGE`: $120\text{–}500\text{ €}$ (es. bolletta luce/gas bimestrale, volo aereo, visita specialistica, rata condominio)
  - `XL`: $> 500\text{ €}$ (es. affitto/mutuo, stipendio, F24, assicurazione annuale)

> **Fallback senza importo**: Grazie al *bucket dropout* applicato in addestramento (15% dei campioni senza fascia importo), il modello mantiene alta precisione anche ricevendo `[OUT] <RAW_STRING>` o solo `<RAW_STRING>`.

### 3.2 Dual-Scope Evaluation ($C_{\text{all}}$ vs $C_{\text{user}}$)

Il Bi-Encoder ONNX produce un solo vettore normalizzato $L_2$ per la transazione: $v \in \mathbb{R}^{384}$.
Sul dispositivo viene mantenuta la matrice pre-calcolata dei prototipi delle **53 micro-categorie canoniche** ($E_{\text{all}} \in \mathbb{R}^{53 \times 384}$), oltre agli eventuali vettori delle categorie custom create dall'utente.

Poiché il prodotto scalare tra un vettore e una matrice $53 \times 384$ richiede **$< 0.02\text{ ms}$** su CPU mobile, l'engine calcola **simultaneamente** due punteggi di cosine similarity:

1. **Scope Globale ($C_{\text{all}}$)**: ricerca su tutte le 53 micro-categorie canoniche
   $$c^*_{\text{global}} = \arg\max_{c \in C_{\text{all}}} \cos(v, e_c), \qquad s_{\text{global}} = \cos(v, e_{c^*_{\text{global}}})$$
2. **Scope Utente ($C_{\text{user}} \subseteq C_{\text{all}} \cup C_{\text{custom}}$)**: ricerca ristretta alle sole categorie (Macro, Micro o Custom) effettivamente abilitate nel profilo dell'utente
   $$c^*_{\text{user}} = \arg\max_{c \in C_{\text{user}}} \cos(v, e_c), \qquad s_{\text{user}} = \cos(v, e_{c^*_{\text{user}}})$$

### 3.3 I 4 Stati Decisionali

Sulla base delle due soglie calibrate di confidenza ($\tau_{\text{high}}$ per assegnazione sicura, $\tau_{\text{low}}$ per soglia di incertezza), la pipeline instrada la transazione in uno dei **4 stati decisionali**:

| Stato | Condizione | Azione dell'Applicazione (On-Device) |
|---|---|---|
| **1. Auto-Assign / Macro Rollup** | $c^*_{\text{global}} \in C_{\text{user}}$ (o sua Macro abilitata) e $s_{\text{user}} \ge \tau_{\text{high}}$ | Assegna automaticamente $c^*_{\text{user}}$ (o esegue il rollup alla relativa Macro per gli utenti minimalisti), senza alcuna interazione richiesta. |
| **2. Missing Macro/Micro Alert (Zero-LLM Category Suggestion)** | $c^*_{\text{global}} \notin C_{\text{user}}$ ma $s_{\text{global}} \ge \tau_{\text{high}}$ | Il modello ONNX riconosce con certezza la spesa ma rileva che la categoria manca nel profilo utente. L'app mostra un suggerimento immediato **Zero-LLM** (senza chiamare alcun LLM cloud): l'utente può **attivare** la nuova categoria suggerita oppure impostare un **Fold-in permanente** (es. rimappare sempre `vices_tobacco` $\rightarrow$ `leisure_entertainment`). |
| **3. Low-Confidence Human-in-the-Loop** | $s_{\text{global}} < \tau_{\text{low}}$ (oppure $s_{\text{user}} < \tau_{\text{low}}$ con nessun match globale forte) | La stringa è ambigua o il merchant locale è ignoto (es. `BONIFICO A FAVORE DI ROSSI`). L'app richiede conferma manuale all'utente proponendo i top-$k$ candidati; la scelta alimenta subito il Livello 0 e il Livello 1 locali. |
| **4. Memoria Continua Locale a 2 Livelli** | Feedback utente / Correzione manuale / Fold-in / Categoria Custom | Aggiorna la conoscenza persistente sul dispositivo in tempo reale **senza alcun retraining del modello ONNX**, acquisendo priorità immediata nelle importazioni successive. |

### 3.4 Architettura della Memoria Continua Locale a 2 Livelli (Senza Retraining ONNX)

Quando l'utente corregge una classificazione, conferma una transazione ambigua (Stato 3), imposta un *fold-in* permanente (Stato 2) o crea una categoria personalizzata, il sistema aggiorna localmente due livelli gerarchici in ordine di precedenza:

1. **Livello 0 — Exact / Normalized Merchant Key Cache (SQLite)**:
   - Estrae una chiave normalizzata della controparte rimuovendo timestamp, codici terminale POS, suffissi numerici variabili (`*1234`, `N. 94819`) e punteggiatura superflua (es. `POS BAR DA GIGI 12/05 MILANO` $\rightarrow$ `OUT|BAR DA GIGI MILANO`).
   - Memorizza in SQLite l'associazione diretta `(normalized_merchant_key, direction) -> target_category_id` (inclusi gli override di *fold-in*).
   - **Costo di lookup**: $< 0.1\text{ ms}$, precisione deterministica al 100% per tutti i pagamenti ricorrenti o sullo stesso esercente.
2. **Livello 1 — User Prototype Embedding Memory (k-NN a 384 dimensioni)**:
   - Salva il vettore $v \in \mathbb{R}^{384}$ estratto dal modello ONNX insieme all'etichetta scelta dall'utente (o aggiorna il centroide prototipale della categoria nel vettore utente).
   - Alle importazioni future, se non scatta il match esatto di Livello 0, il motore confronta $v$ tramite cosine similarity sia contro i 53 prototipi standard sia contro gli embedding memorizzati dall'utente (**k-NN locale a 384D**).
   - **Beneficio chiave**: riconosce automaticamente **varianti future dello stesso merchant** con stringhe diverse (es. `PAGAMENTO SDD PALESTRA OLIMPIA` dopo aver etichettato `POS PALESTRA OLIMPIA SRL`) e supporta nativamente **categorie custom create dall'utente** (es. *"Ristrutturazione Casa"*, *"Collezione Vinili"*) con apprendimento *few-shot* immediato e 100% privato.
