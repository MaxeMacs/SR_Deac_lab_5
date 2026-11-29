# SDR — Laborator 05: Content-Based Recommendations Using Cosine Similarity

Acest proiect implementează un sistem de recomandare **content-based** pentru filme, calculând scorurile de **Cosine Similarity** pe baza descrierilor textuale (`overview`) ale filmelor din dataset-ul TMDB (`movies.csv`).

---

## 1. Dataset utilizat (`movies.csv`)
- **Sursă**: TMDB 5000 Movie Dataset (`movies.csv`)
- **Număr total de înregistrări**: `4,803` filme (`4,799` filme cu rezumat valid în câmpul `overview`)
- **Câmpul de text analizat**: `overview` (rezumatul / descrierea acțiunii fiecărui film), alături de metadate descriptive (`title`, `genres`) pentru afișarea și validarea recomandărilor.

---

## 2. Pipeline de preprocesare și calcul Cosine Similarity (`movie_similarity.py`)

Pornind de la tutorialul din laborator (`TfidfVectorizer` + `cosine_similarity` din `scikit-learn`), scriptul parcurge următorii pași:

1. **Preprocesarea textului (`preprocess_text`)**:
   - Decodarea entităților HTML și eliminarea eventualelor tag-uri HTML (`html.unescape` + `re`).
   - Transformarea întregului text în litere mici (*lowercase*).
   - Eliminarea cifrelor, semnelor de punctuație și a caracterelor speciale.
   - Eliminarea cuvintelor de legătură (*stopwords* în limba engleză din `ENGLISH_STOP_WORDS`).
   - Normalizare morfologică / lematizare (*lemmatization*) pentru reducerea cuvintelor la forma de bază (ex.: plurale, sufixe verbale `-ing`, `-ed`).
2. **Vectorizare TF-IDF (`TfidfVectorizer`)**:
   - Matricea TF-IDF rezultată are dimensiunea **`4,799 × 16,578`** (`16,578` termeni unici în vocabular).
3. **Calculul matricei Cosine Similarity (`cosine_similarity`)**:
   - Se calculează matricea completă de similaritate **`4,799 × 4,799`** între toate perechile de filme:
     $$\text{sim}(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}$$

---

## 3. Evidențierea rezultatelor — Perechi de filme asemănătoare

### Perechea evidențiată #1 (Scor maxim în dataset: `0.5910`)
- **Film 1**: **The Walk** *(Adventure, Drama, Thriller)*
  > *"The story of French high-wire artist Philippe Petit's attempt to cross the Twin Towers of the World Trade Center in 1974."*
- **Film 2**: **Man on Wire** *(Thriller, Documentary, Crime, History)*
  > *"On August 7th 1974, French tightrope walker Philippe Petit stepped out on a high wire, illegally rigged between New York's World Trade Center twin towers, then the world's tallest buildings. After nearly an hour of performing on the wire, 1,350 feet above the sidewalks of Manhattan, he was arrested. This fun and spellbinding documentary chronicles Philippe Petit's 'highest' achievement."*
- **De ce are sens similaritatea (`0.5910`)**: Deși titlurile nu au niciun cuvânt comun și filmele aparțin unor registre diferite (film artistic biografic vs. documentar), ambele prezintă **exact același eveniment real**: traversarea pe sârmă dintre Turnurile Gemene (*World Trade Center*) realizată de acrobatul francez **Philippe Petit** în anul 1974. Termenii cheie cu pondere TF-IDF ridicată (`philippe`, `petit`, `wire`, `high`, `twin`, `tower`, `world`, `trade`, `center`, `french`) conduc la un scor ridicat și demonstrează eficiența abordării *content-based*.

### Perechea evidențiată #2 (Franciză animată: `0.5302`)
- **Film 1**: **Toy Story 3** *(Animation, Family, Comedy)*
  > *"Woody, Buzz, and the rest of Andy's toys haven't been played with in years. With Andy about to go to college, the gang find themselves accidentally left at a nefarious day care center. The toys must band together to escape and return home to Andy."*
- **Film 2**: **Toy Story** *(Animation, Comedy, Family)*
  > *"Led by Woody, Andy's toys live happily in his room until Andy's birthday brings Buzz Lightyear onto the scene. Afraid of losing his place in Andy's heart, Woody plots against Buzz. But when circumstances separate Buzz and Woody from their owner, the duo eventually learns to put aside their differences."*
- **De ce are sens similaritatea (`0.5302`)**: Ambele filme fac parte din aceeași serie și împărtășesc personajele și temele centrale (`woody`, `buzz`, `andy`, `toy`).

---

## 4. Top 10 cele mai similare perechi de filme din dataset

| Rang | Film 1 | Film 2 | Cosine Similarity |
| ---: | :--- | :--- | :---: |
| 1 | *The Walk* | *Man on Wire* | **0.5910** |
| 2 | *Oliver Twist* | *Oliver!* | **0.5362** |
| 3 | *Toy Story 3* | *Toy Story* | **0.5302** |
| 4 | *Shrek the Third* | *Shrek 2* | **0.5268** |
| 5 | *Toy Story 3* | *Toy Story 2* | **0.5134** |
| 6 | *Halloween: The Curse of Michael Myers* | *Halloween 4: The Return of Michael Myers* | **0.5060** |
| 7 | *Child's Play 2* | *Child's Play* | **0.5057** |
| 8 | *Snow White and the Huntsman* | *Snow White and the Seven Dwarfs* | **0.4940** |
| 9 | *Alien: Resurrection* | *Ripley's Game* | **0.4866** |
| 10 | *The Godfather: Part II* | *The Godfather* | **0.4853** |

### Exemple de recomandări pentru un film dat (`The Dark Knight`)
1. *The Dark Knight Rises* — `0.3436`
2. *Batman Returns* — `0.2799`
3. *Batman: The Dark Knight Returns, Part 2* — `0.2419`
4. *Batman Forever* — `0.2319`
5. *Batman Begins* — `0.2156`

---

## 5. Vizualizarea matricei de similaritate (eșantion primele 15 filme)

![Cosine Similarity Heatmap](outputs/similarity_heatmap.png)

*(Chiar și în primele 15 filme din dataset se observă scoruri ridicate între filme înrudite, precum `Spectre` și `Quantum of Solace` cu `0.19`, sau `The Dark Knight Rises` și `Batman v Superman` cu `0.15`.)*

---

## 6. Rulare și fișiere generate

### Instalare dependențe
```bash
pip install -r requirements.txt
```

### Rulare script
```bash
python movie_similarity.py
```

### Fișiere rezultate în directorul `outputs/`
- `outputs/top_similar_movies.csv` — Top 25 perechi de filme cu cel mai mare scor *cosine similarity* din întregul dataset (`4,799 × 4,799`).
- `outputs/similarity_matrix_sample.csv` — Sub-matricea de similaritate (`15 × 15`) exportată în format tabelar CSV.
- `outputs/similarity_heatmap.png` — Reprezentarea grafică (*heatmap*) a sub-matricei de similaritate.
