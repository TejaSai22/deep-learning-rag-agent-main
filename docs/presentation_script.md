# Neural Nexus - RAG Agent Presentation Script

**Project:** Deep Learning Prep Chatbot
**Team:** Neural Nexus
**Members:** 
- **Spoorthi Haassan Sathyanarayana** (Data Manager / Corpus Architect)
- **Teja Sai Srinivas Kunisetty** (Backend Engineer / Pipeline Engineer)
- **Sreyesh Varma Konduru** (UI Designer / UX Lead)
- **Vikram Batchu** (AI Prompt Engineer)

---

## Slide 1: Introduction & App Design
**Speaker:** Sreyesh Varma Konduru (UI Designer)

**Sreyesh:** 
"Hello everyone! We are Team Neural Nexus, and today we're excited to show you our Deep Learning Study Chatbot. Our goal was to build a smart AI assistant that gives highly accurate answers without making things up. 

As the UI Designer, my job was to make the app very easy and fun to use. We built our app using Streamlit. On the left side, you can easily drag and drop your study guides and PDF textbooks into the system. It even shows you a 'health check' so you know exactly what topics the AI has learned!

On the right side is the chat screen. It's not just a basic chat—you can filter answers by topic or difficulty. Best of all, every time the bot answers a question, it shows you exactly which document it got the answer from. This means you can always trust the information.

Next, Spoorthi will explain how we teach the AI all this information."

---

## Slide 2: Loading the Documents
**Speaker:** Spoorthi Haassan Sathyanarayana (Data Manager)

**Spoorthi:**
"Thank you, Sreyesh. As the Data Manager, my job was to make sure the AI reads our study materials perfectly.

We feed the system different kinds of files, like Markdown notes and dense research PDFs. Big files are too much for the AI to read at once, so we chop them into smaller 'chunks' of about a few sentences each. We make sure these chunks overlap a little bit so sentences don't get cut in half.

A big problem we had to solve was duplicate files. If a user uploads the same PDF twice, it normally clogs up the system. We fixed this by giving every single chunk of text a unique fingerprint. If the system sees a fingerprint it recognizes, it simply ignores it. This keeps our database fast and clean!

Now, Teja will speak on how we search through all this data."

---

## Slide 3: The Search Engine 
**Speaker:** Teja Sai Srinivas Kunisetty (Backend Engineer)

**Teja:**
"Thanks, Spoorthi. As the Backend Engineer, my job was to build the pipeline that connects your question to the right answers.

Before we even search the database, our system is smart enough to rewrite your question into strong keywords so it finds better results. It fetches the top 4 best matches for your search.

But our best feature is our 'Hallucination Guard'. AI bots love to make up fake answers when they don't know something. To stop this, our system checks how closely the documents actually match your question. If the match is too low, our code physically blocks the AI from answering, and instead politely tells you it doesn't know the answer. 

This makes our bot extremely reliable. Vikram will now explain how we talk to the AI brain."

---

## Slide 4: AI Brain & Instructions
**Speaker:** Vikram Batchu (AI Prompt Engineer)

**Vikram:**
"Thank you, Teja. As Prompt Engineer, my job was to make sure the AI brain behaves correctly and securely.

We give the AI very strict hidden instructions: it is absolutely banned from making up information, and it is only allowed to use the text we give it. 

We also designed the code so we aren't locked into using just one company's AI. Our system is built so we can easily swap out the brain from ChatGPT to another model with zero extra work for the rest of the team.

Finally, we track the entire conversation history, so the AI remembers what you were talking about five questions ago and you can have a natural, ongoing chat."

---

## Slide 5: Conclusion & Future Ideas
**Speaker:** Sreyesh Varma Konduru (or All Team Members)

**Sreyesh (or Team):**
"To wrap up, when we tested our chatbot, it worked great! It can easily pull answers from different textbooks at the same time and handles tricky questions perfectly without guessing.

If we had more time, we would build a background worker so that when you upload a massive 500-page book, the screen doesn't freeze while it's thinking. We'd also add a secondary check to rank the search results perfectly.

We had a great time building this app and learning how to build smart AI systems. Thank you for your time, and we'd love to take any questions!"
