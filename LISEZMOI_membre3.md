# Mise a jour Membre 3 (v4) : a copier dans le depot (memes chemins)

Remplacer :
- agents/decision_agent.py      (reecrit : utilise agents/protocol.py, contrat de docs/messages.md)
- fuzzy/fuzzy_system.py         (statuts CLAIR/INCERTAIN + fonction build_decision)
- app/backend.py                (adaptateur vers agents/client.py + detection du serveur XMPP)
- app/streamlit_app.py
- tests/test_fuzzy.py

Ajouter :
- evaluation/__init__.py
- evaluation/eval_fuzzy.py
- README.md
- requirements.txt
