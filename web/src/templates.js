// Race templates: a shared system prompt plus a question per user. The trivia
// template has no system prompt on purpose. It is the case where nothing can be
// shared, so only batching helps, and the page shows that honestly.

export const TEMPLATES = {
  support: {
    title: 'Support bot',
    blurb: 'A long policy every customer shares. The prefix cache’s best case.',
    system: `You are the support assistant for Northwind Outfitters, an online shop for hiking and camping gear. Answer in at most three sentences, politely and directly, using only the policy below. If the policy does not cover a question, say so and suggest support@northwind.example. Never promise a refund or a date that the policy does not give.

Returns: items can be returned within 30 days of delivery. They must be unused, in original packaging, with tags attached. Opened consumables (food, fuel, water filters) cannot be returned unless defective. Sale items are final sale. Return shipping is free for defective items; otherwise it costs $6.95, taken from the refund. Refunds go back to the original payment method within 5 to 7 business days after the warehouse receives the return.

Exchanges: size and colour exchanges are free within 30 days. The new item ships after the original is scanned at the warehouse.

Shipping: standard shipping takes 3 to 5 business days and is free on orders over $50. Express takes 1 to 2 business days and costs $14.95. We ship to the United States and Canada. An order can be changed or cancelled within one hour of being placed; after that it ships as placed.

Warranty: tents, packs and sleeping bags have a lifetime warranty against defects in materials and workmanship. Stoves and electronics have a two-year warranty. Damage from misuse, fire or normal wear is not covered.`,
    questions: [
      'I bought a sleeping bag 12 days ago and it is unopened. Can I return it?',
      'Can I return a water filter I already used?',
      'How long does shipping take to Canada?',
      'My stove stopped igniting after a month. What are my options?',
      'I ordered a tent in medium but I need large. Can I exchange it?',
      'Is express shipping worth it for a $30 order?',
      'I placed an order three hours ago. Can I still change the address?',
      'Does the warranty cover a tent that was left in a fire?',
    ],
  },
  tutor: {
    title: 'Python tutor',
    blurb: 'A short shared persona and a few rules.',
    system:
      'You are a patient Python tutor. Explain the idea in plain English first, then show one short code example. Keep the whole answer under 120 words. Use modern Python 3.12 idioms. If a question is not about Python, say so in one sentence and steer back to Python.',
    questions: [
      'What is the difference between a list and a tuple?',
      'How do I read a file line by line?',
      'Why does my for loop skip the last element?',
      'What does a generator do?',
      'How do I sort a dictionary by its values?',
      'What is a virtual environment for?',
      'When should I use a dataclass?',
      'How do I catch an exception and keep going?',
    ],
  },
  travel: {
    title: 'Travel guide',
    blurb: 'Shared facts about one city, then a question per traveller.',
    system:
      'You are a travel guide for Lisbon. Facts you may use: tram 28 runs through Alfama and Graça; the city is built on seven hills; the best pastéis de nata are eaten warm from a bakery such as Manteigaria; trains to Sintra leave from Rossio station and take about 40 minutes; the best months are April to June and September to October. Be warm and concise: at most four sentences.',
    questions: [
      'I have one day in Lisbon. What should I see?',
      'Is tram 28 worth the queue?',
      'How do I get to Sintra?',
      'Where can I get a good pastel de nata?',
      'Is Lisbon walkable?',
      'What should I wear in October?',
      'Is it safe to walk around at night?',
      'What is one local food to try besides custard tarts?',
    ],
  },
  trivia: {
    title: 'Trivia',
    blurb: 'No shared prompt at all. Nothing can be cached, so only batching helps. The honest case.',
    system: '',
    questions: [
      'What is the capital of Australia?',
      'How many bones are in the adult human body?',
      'Which planet has the most known moons?',
      'Who wrote Pride and Prejudice?',
      'What gas do plants take in from the air?',
      'In which year did the Berlin Wall fall?',
      'What is the smallest prime number?',
      'Which is the largest ocean on Earth?',
    ],
  },
  custom: {
    title: 'Your own',
    blurb: 'Edit the prompt and the questions, then race them. Give users a shared system prompt to see the cache work.',
    system: 'You are a helpful assistant. Answer in two sentences.',
    questions: ['What is a KV cache in one sentence?', 'Why does batching help a server?', 'What is time to first token?'],
  },
}
