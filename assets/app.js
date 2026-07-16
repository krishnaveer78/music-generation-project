const chatMessages = document.getElementById('chatMessages');
const chatForm = document.getElementById('chatForm');
const chatInput = document.getElementById('chatInput');
const chips = document.querySelectorAll('.chip');

function addMessage(text, sender) {
  const wrapper = document.createElement('div');
  wrapper.className = `message ${sender}`;
  const textNode = document.createElement('div');
  textNode.textContent = text;
  wrapper.appendChild(textNode);
  const time = document.createElement('div');
  time.className = 'meta';
  time.textContent = sender === 'user' ? 'You' : 'Assistant';
  wrapper.appendChild(time);
  chatMessages.appendChild(wrapper);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function generateMusicIdea(input) {
  const notes = ['C4', 'E4', 'G4', 'A4', 'F4', 'D4', 'B3', 'G3'];
  const chords = ['Am', 'F', 'C', 'G'];
  const seed = Array.from(input).reduce((sum, char) => sum + char.charCodeAt(0), 0);
  const start = seed % notes.length;
  const pattern = [];
  for (let i = 0; i < 4; i += 1) {
    pattern.push(notes[(start + i) % notes.length]);
  }
  const chord = chords[seed % chords.length];
  return { pattern, chord };
}

function buildResponse(input) {
  const text = input.trim().toLowerCase();

  if (!text) {
    return 'Ask me about the project, how it works, or request a melody idea.';
  }

  if (text.includes('hello') || text.includes('hi')) {
    return 'Hello! I can help explain this GitHub Pages version of the music project and generate a simple browser-based melody idea.';
  }

  if (text.includes('about') || text.includes('project')) {
    return 'This project is a browser-friendly version of the music-generation experience. It uses HTML, CSS, and JavaScript so it can run on GitHub Pages without a Python server.';
  }

  if (text.includes('run') || text.includes('start') || text.includes('how')) {
    return 'Open this page in a browser and use the chat box. For local testing, you can open the index file directly. The Python training and MIDI export features are not available here.';
  }

  if (text.includes('unavailable') || text.includes('python') || text.includes('feature')) {
    return 'The following features are unavailable on GitHub Pages without Python: model training, MIDI file output, and real-time object tracking. The closest JavaScript equivalent here is the in-browser melody generator below.';
  }

  if (text.includes('generate') || text.includes('melody') || text.includes('music') || text.includes('song')) {
    const idea = generateMusicIdea(input);
    return `A browser-only melody idea: ${idea.pattern.join(' → ')} with a ${idea.chord} chord progression. This is a lightweight JavaScript preview rather than a trained model output.`;
  }

  return 'I can answer questions about the project, explain what works on GitHub Pages, or create a simple melody idea in JavaScript.';
}

function renderResponse(input) {
  const response = buildResponse(input);
  addMessage(response, 'bot');
  if (response.includes('melody idea')) {
    const idea = generateMusicIdea(input);
    const preview = document.createElement('div');
    preview.className = 'music-preview';
    preview.innerHTML = `<strong>Preview:</strong> Notes ${idea.pattern.join(' • ')} • Chord ${idea.chord}`;
    chatMessages.appendChild(preview);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }
}

chatForm.addEventListener('submit', (event) => {
  event.preventDefault();
  const value = chatInput.value.trim();
  if (!value) return;
  addMessage(value, 'user');
  chatInput.value = '';
  setTimeout(() => renderResponse(value), 300);
});

chips.forEach((chip) => {
  chip.addEventListener('click', () => {
    const message = chip.dataset.message;
    addMessage(message, 'user');
    setTimeout(() => renderResponse(message), 300);
  });
});

addMessage('Hello! I am the project assistant. Ask me about the music generation project or request a browser-only melody idea.', 'bot');
