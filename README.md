# TwelveGPT Educational

## Description

TwelveGPT Educational is a basic retrieval augmented chatbot for making reports about data.
The system is set up in a general way, to allow users to build bots which talk about data. 

The football scout botdisplays a distribution plot regarding football player's performance in various metrics. It then starts a chat giving an AI generated summary of the player's performance and asks a variety of questions about the player. 

This is **not** the Twelve GPT product, but rather a (very) stripped down version of our code 
to help people who would like to learn how to build bots to talk about football data. There are lots of things which Twelve GPT can do, which TwelveGPT Educational cannot do. But we want more people to learn about the methods we use and to do this **TwelveGPT Educational** is an excellent alternative. We have thus used the the GNU GPL license which requires that all the released improved versions are also be free software. This will allow us to learn from each other in developing better 

If you work for a footballing organisation and would like to see a demo of the full Twelve GPT product then please email us at hello@twelve.football.

The design and code for this project was by Matthias Green, David Sumpter and Ágúst Pálmason Morthens. 

## Centre Back Pairing Analyst

This fork adds a **Centre Back Pairing Analyst** page on top of TwelveGPT Educational. It evaluates Premier League centre-backs (2024-25) on three qualities — **ground duelling**, **aerial duelling** and **ball playing** — and lets you chat about individual defenders, CB pairings and potential partners or replacements.

Built by Giorgis Tsoukaris

![CB Pairing Analyst app](pictures/cb_pairing/app_overview.png)

### How it works

A chat router reads the user's question and calls the appropriate tool. Each tool returns the player data, which is turned into text using *wordalised* descriptions of the three qualities and their sub-metrics (e.g. duel success rate, possession win rate, discipline, aerial success rate, pass safety, xT per pass, carries).

| Tool | What it does | Example questions |
|---|---|---|
| Individual CB summary | Summarises a single defender, shown with a radar plot and a sub-metric distribution plot | "How good is Pau Torres?", "What are his strengths?", "Is he good at ground duelling?" |
| Pair evaluation | Evaluates the combined quality and similarity of two CBs, and how many minutes they have played together | "What's their combined quality?", "Are they too similar?", "Have they played together?" |
| Better partner / replacement | Recommends a complementary partner based on the weakest quality, or finds a player with a similar profile | "Who fits better next to this defender?", "Which player improves aerial ability?", "Who can be a similar replacement?" |

General questions about the metrics are answered directly from the wordalisation, without calling a tool.

![Wordalisation answers](pictures/cb_pairing/chat_wordalisation.png)

### Distribution plot

The distribution plot shows every Premier League centre-back on each sub-metric, grouped by quality (ground duel, aerial duel, ball playing), with the selected player or pair highlighted. Ask for it in the chat, e.g. "Show me where they rank".

![Sub-metric distribution plot for V. van Dijk and W. Saliba](pictures/cb_pairing/distribution_plot.png)

### Individual CB summary

<p>
  <img src="pictures/cb_pairing/radar_single.png" alt="Pau Torres quality radar" width="360">
</p>

![Player summary chat](pictures/cb_pairing/chat_player_summary.png)

### Pair evaluation

Comparing two centre-backs gives a clear summary of the three core qualities, with extra depth from selected sub-metrics.

<p>
  <img src="pictures/cb_pairing/radar_pair.png" alt="Pau Torres and E. Konsa quality radar" width="360">
</p>

![Pair evaluation chat](pictures/cb_pairing/chat_pair_evaluation.png)

### Better partner: perfect fit (in progress)

The aim is to learn which centre-back attributes reduce xG conceded. A regression model takes all quality sub-metrics as input and predicts team xG conceded. The point is not only prediction: the model's feature importances are used as weights to score players and evaluate how well two centre-backs complement each other.

### Limitations and future steps

- **Wordalisation quality**: needs more trial-and-error tuning.
- **Simplified pairing logic**: biased toward top players, because they score highly across most weighted metrics.
- **No tactical context**: the same pairing may perform differently depending on the tactical setup or formation.
- **Occasional hallucination**: other LLMs may do better or worse.
- **Tracking data**: adding it would capture physicality and spatial control.

## Usage

This application was made with Streamlit.  To run locally, first create .streamlit/secrets.toml with keys, etc... then run:
```bash
conda create --name streamlit_env
conda activate streamlit_env
pip install -r requirements.txt
streamlit run app.py
```
Once you have made changes to the code, save, move focus to the streamlit tab, then press c to clear caches if necessary, then r to rerun. 

You also need to have access to GPT API to use this package. Alternatively, you need access to Gemini API but that requires changes to the [.streamlit/secrets.toml](.streamlit/secrets.toml) file (see below).

## How does it work?
### App
Streamlit reruns the code every time the user interacts with the app. This code is located in app.py. The user selects a player and the visual and word report starts to generate.

The application builds primarily around five classes: data_sources, visual, description, chat and embeddings. We now describe these in turn.

### Data sources

The code data_sources.py consists of three classes:

**class Data()**: Gets, processes and manage various forms of data. The data is primarily stored in data.df
**class Stats(Data)**: Calculates z-scores, ranks and pct_ranks, adding these to stats.df

While the above classes can be adapted to any data source, the last class is specifically for football player data.

**class PlayerStats(Stats)**: Loads in a dataframe of statistics about forwards. The data is loaded in from data/events/Forwards.csv. This data is in turn generated by saving a dataframe from the following tutorial about scouting: https://soccermatics.readthedocs.io/en/latest/gallery/lesson3/plot_RadarPlot.html

It provided the following statistics: Non-penalty goals, Assists, Key passes, Smart passes, Ariel duels won, Ground attacking duels won, Non-penalty expected goals, Passes ending in final third, Receptions in final third for players in the Premier League 2017/18 season.

### Visual

There is quite a lot of code here, but it is primarily about making nice visuals. Of particular interest our **add_player(...)** and **add_players(...)** which add the focal player and compare him to the other players in the data.

### Description

It is in this part of the code where we start doing something novel. The three most important functions for creating a text are:

**get_intro_messages()**: This sets up the bot and explains to it what it does.
**synthesize_text()**: This converts the stats.df to a description in words of what the data says.
**get_prompt_messages()**: This is the prompt which tells GPT3 or GPT4 how to use the texts supplied.

A key to success of prompting lies in two types of files, known as describe and gpt_example files. These are given for this application in 
data/describe/Forward
and
data/gpt_examples/Forward

By clicking on the expander in the Description messages you can see how they have been used to construct a prompt to GPT4. It is this prompt which then generates the text under the figure.

### Chat

The chat also utilises prompting of GPT to allow user questions to be answered. This is the bot.

The key function here is **handle_input(input)** which puts together a query combining:

1, An instruction for the bot, which set up by **instruction_messages()**.
2, The previous conversation
3, And relevant information about the player and for answering the questuon, from  **get_relevant_info(input)**.

The get_relevant_info(input) both retrieves the synthesize_text() from the description and searches a library of embedded questions to find relevant info. To do this the input is embedded in order to search the database of embedded questions for relevant entries. 

### Embeddings

Certain files in /data/describe/ contain question-answer pairs that are embedded by pages/embedder.py. You can run this app by clicking on 'Embedding Tool' in top left corner of the app. This is then used to search (using cosine similarity) for the best question-answer pairs for answering the users query.


### Using Open AI API
To use Open AI you need a API key. Then you need to add the following lines to your [.streamlit/secrets.toml](.streamlit/secrets.toml) file.

```toml
USE_GEMINI = false
GPT_BASE = "address of you deployment of Chat GPT"
GPT_VERSION = "version date"
GPT_KEY = "your key"
GPT_CHAT_MODEL = "chat model name"
GPT_EMBEDDINGS_MODEL = "embedding model name"
```

### Using Gemini API
If, instead of using OpenAI's API, you want to use Google's. You need to add the following lines to your [.streamlit/secrets.toml](.streamlit/secrets.toml) file.

```toml
USE_GEMINI = true
GEMINI_API_KEY = "YOUR_API_KEY"

# Can use any chat model
GEMINI_CHAT_MODEL = "gemini-1.5-flash"

# Can use any embedding model
GEMINI_EMBEDDING_MODEL = "models/text-embedding-004"
```
