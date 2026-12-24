# 🌾 IndiaMandi — a look through Indian crop prices

**Parked.** This project explores 172,585 government crop price records from 16 Indian states, 19 February to 19 May 2025. The data is not updated.

- **Still works:** the price explorer, in the [app](https://indiamandi.streamlit.app/) (press the button if it is asleep, then open the Price Explorer tab) or on your own computer.
- **No longer works in the app:** the AI question tab. Its API key was revoked, so questions return an error. The code is still here and runs with your own key.

![Price Explorer](screenshots/price_explorer.png)

---

## What Is in the Data

- **Source:** [data.gov.in](https://data.gov.in), daily commodity prices by market (mandi)
- **Records:** 172,585, over 90 days
- **Coverage:** 16 states, 269 markets, 144 commodities
- **Fields:** state, district, market, commodity, variety, grade, lowest, highest and most common (modal) price

The app's sidebar says 268 markets because it counts market names. Haryana and Uttar Pradesh each have a market called Fatehabad, so there are 269.

This is not all of India. Large states such as Maharashtra and Karnataka are missing, and Madhya Pradesh has only 314 records.

---

## What the Data Shows

Prices are averages of the reported modal price, in rupees per quintal (100 kg). They are not weighted by how much was sold.

| Question | Finding |
|---|---|
| Where are staples cheapest? | Madhya Pradesh has the lowest average for onion (₹599) and potato (₹391), Uttar Pradesh for tomato (₹863). Kerala averages 3.0 to 8.5 times the cheapest state. |
| Did prices move from February to May? | Hardly. The monthly averages of the five most recorded crops moved by less than 3%. |
| Which crop's prices vary most? | Dry ginger, but mostly because of Kerala: ₹29,910 on average there, against ₹4,260 to ₹6,244 in the other four states that report it. |
| How wide is the range for one crop? | Banana: 90% of records are between ₹1,292 and ₹6,362. |
| Where do onion prices swing most? | Some Kerala markets, such as Chengannur (49% variation). The typical Kerala market is much steadier (4.7%, against 3.1% in Haryana). |

**Correction, December 2026.** An earlier version said Madhya Pradesh was also cheapest for tomato, that okra prices rose into summer, and that Kerala's markets are 40 times more volatile than Haryana's. The data does not support these. The 40 times compared one market in Kerala with one in Himachal Pradesh.

The charts are in the [notebook](notebooks/eda.ipynb).

---

## How the Question Tab Worked

![The question tab when it was running](screenshots/ai_chat.png)

1. **Find records.** On a computer where the vector database has been built, the question is matched to price records by meaning (ChromaDB and all-MiniLM-L6-v2). Without that database it falls back to a keyword search for crop and state names with pandas.
2. **Add averages.** Code works out the cheapest, dearest and state averages for the crop that was found.
3. **Write the answer.** Claude gets those records and averages and is told to use only them.

The repo has no test of how accurate the answers were. The instructions tell the model not to guess, but nothing in the code checks that it obeys.

---

## Tech Stack

| Part | Used for |
|---|---|
| Pandas, PyArrow | Cleaning the raw CSV and storing it as Parquet |
| Streamlit, Plotly | The app and its charts |
| ChromaDB, sentence-transformers | Optional search by meaning |
| Anthropic Claude API | Writing answers in the question tab |

---

## Project Structure

```
indiamandi/
├── src/
│   ├── ingest.py      # Data download + cleaning + feature engineering
│   ├── embed.py       # Vector embedding pipeline (ChromaDB + SentenceTransformer)
│   ├── agent.py       # Finds records and asks Claude
│   └── app.py         # Streamlit web application
├── data/
│   ├── raw/           # Downloaded CSVs from data.gov.in
│   └── clean/         # Processed Parquet files
├── notebooks/
│   ├── eda.ipynb      # Exploratory analysis
│   └── charts/        # Generated EDA visualizations
├── screenshots/       # App screenshots for README
├── chroma_db/         # Persistent vector database (gitignored)
├── requirements.txt
└── README.md
```

---

## Run It Yourself

The cleaned data is in the repo, so the price explorer needs no API key and no setup steps beyond these.

```bash
git clone https://github.com/errorboy4O4/indiamandi.git
cd indiamandi
pip install -r requirements.txt

# The app needs this file to exist. Leave the key empty to use only the price explorer.
mkdir -p .streamlit
echo 'ANTHROPIC_API_KEY = ""' > .streamlit/secrets.toml

streamlit run src/app.py
```

To use the question tab, put your own Anthropic API key in that file. To search by meaning instead of keywords, run `python src/embed.py` first.

---

## Built By

**Kaushik Gaur** — IITM Data Science, 3rd Year

- GitHub: [@errorboy4O4](https://github.com/errorboy4O4)

---

## License

This project uses open government data from [data.gov.in](https://data.gov.in) under India's Open Government Data License.