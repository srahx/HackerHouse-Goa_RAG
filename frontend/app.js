let mediaRecorder = null;
let audioChunks = [];
let isRecording = false;

const micBtn = document.getElementById('micBtn');
const recordingStatus = document.getElementById('recordingStatus');
const textForm = document.getElementById('textForm');
const queryInput = document.getElementById('queryInput');
const answerText = document.getElementById('answerText');
const transcriptionBox = document.getElementById('transcriptionBox');
const transcriptionText = document.getElementById('transcriptionText');
const guardrailBadge = document.getElementById('guardrailBadge');
const sourcesContainer = document.getElementById('sourcesContainer');

// Latency Cards
const latStt = document.getElementById('lat-stt');
const latRetrieval = document.getElementById('lat-retrieval');
const latGeneration = document.getElementById('lat-generation');
const latTotal = document.getElementById('lat-total');

function fillQuery(text) {
  queryInput.value = text;
  submitTextQuery(text);
}

// Microphone Recording logic
micBtn.addEventListener('click', async () => {
  if (!isRecording) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorder = new MediaRecorder(stream);
      audioChunks = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunks.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
        submitAudioQuery(audioBlob);
      };

      mediaRecorder.start();
      isRecording = true;
      micBtn.classList.add('recording');
      micBtn.querySelector('.mic-text').textContent = 'Stop Recording';
      recordingStatus.classList.remove('hidden');
    } catch (err) {
      alert('Microphone access denied or unavailable in browser: ' + err.message);
    }
  } else {
    mediaRecorder.stop();
    isRecording = false;
    micBtn.classList.remove('recording');
    micBtn.querySelector('.mic-text').textContent = 'Hold or Click to Speak';
    recordingStatus.classList.add('hidden');
  }
});

textForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = queryInput.value.trim();
  if (q) submitTextQuery(q);
});

async function submitTextQuery(qText) {
  resetUI();
  setStepActive('step-router');
  
  const formData = new FormData();
  formData.append('text', qText);
  formData.append('language', 'en');

  await sendQuery(formData);
}

async function submitAudioQuery(audioBlob) {
  resetUI();
  setStepActive('step-stt');
  
  const formData = new FormData();
  formData.append('file', audioBlob, 'voice_query.wav');
  formData.append('language', 'en');

  await sendQuery(formData);
}

async function sendQuery(formData) {
  try {
    answerText.textContent = "Processing RAG pipeline...";

    setStepActive('step-retrieval');
    const response = await fetch('/api/query', {
      method: 'POST',
      body: formData
    });

    setStepActive('step-generation');
    const data = await response.json();
    setStepActive('step-guardrail');

    renderResults(data);
  } catch (err) {
    answerText.textContent = "Error executing RAG request: " + err.message;
    guardrailBadge.className = "guardrail-badge refused";
    guardrailBadge.textContent = "ERROR";
    guardrailBadge.classList.remove('hidden');
  }
}

function renderResults(data) {
  if (data.transcription) {
    transcriptionText.textContent = data.transcription;
    transcriptionBox.classList.remove('hidden');
  } else {
    transcriptionBox.classList.add('hidden');
  }

  answerText.textContent = data.answer;

  // Guardrail badge status
  guardrailBadge.classList.remove('hidden');
  if (data.status === 'SUCCESS') {
    guardrailBadge.className = 'guardrail-badge success';
    guardrailBadge.textContent = 'GROUNDED ✓';
  } else {
    guardrailBadge.className = 'guardrail-badge refused';
    guardrailBadge.textContent = data.status.replace(/_/g, ' ');
  }

  // Latency breakdown
  const lat = data.latency || {};
  latStt.textContent = `${lat.stt_ms || 0.0} ms`;
  latRetrieval.textContent = `${(lat.retrieval_ms || 0.0) + (lat.rrf_ms || 0.0)} ms`;
  latGeneration.textContent = `${lat.generation_ms || 0.0} ms`;
  latTotal.textContent = `${lat.total_ms || 0.0} ms`;

  // Sources & Citations
  sourcesContainer.innerHTML = '';
  if (data.sources && data.sources.length > 0) {
    data.sources.forEach((s) => {
      const card = document.createElement('div');
      card.className = 'source-card';
      card.innerHTML = `
        <div class="source-meta">
          <span>Chunk: ${s.chunk_id || 'N/A'}</span>
          <span>Doc: ${s.document_id || 'N/A'}</span>
        </div>
        <p class="source-text">${s.text || 'Context passage verified.'}</p>
      `;
      sourcesContainer.appendChild(card);
    });
  } else {
    sourcesContainer.innerHTML = '<p class="empty-sources">No citations retrieved or query was refused by guardrail.</p>';
  }
}

function resetUI() {
  guardrailBadge.classList.add('hidden');
  document.querySelectorAll('.step').forEach(s => s.classList.remove('active'));
}

function setStepActive(stepId) {
  const el = document.getElementById(stepId);
  if (el) el.classList.add('active');
}
