const input = document.querySelector('#imageInput');
const dropzone = document.querySelector('#dropzone');
const detectButton = document.querySelector('#detectButton');
const fileName = document.querySelector('#fileName');
const status = document.querySelector('#status');
const comparison = document.querySelector('#comparison');
const detectionsPanel = document.querySelector('#detectionsPanel');
const originalImage = document.querySelector('#originalImage');
const resultImage = document.querySelector('#resultImage');
const detectionList = document.querySelector('#detectionList');
const countBadge = document.querySelector('#countBadge');
const downloadButton = document.querySelector('#downloadButton');
let selectedFile;

function showStatus(message, kind = '') { status.textContent = message; status.className = `status ${kind}`; }
function selectFile(file) {
  if (!file) return;
  if (!['image/jpeg', 'image/png'].includes(file.type)) { showStatus('Please select a JPG or PNG image.', 'error'); return; }
  if (file.size > 10 * 1024 * 1024) { showStatus('Please choose an image smaller than 10 MB.', 'error'); return; }
  selectedFile = file;
  fileName.textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  originalImage.src = URL.createObjectURL(file);
  detectButton.disabled = false;
  comparison.classList.add('hidden'); detectionsPanel.classList.add('hidden'); showStatus('');
}
input.addEventListener('change', () => selectFile(input.files[0]));
['dragenter', 'dragover'].forEach(event => dropzone.addEventListener(event, e => { e.preventDefault(); dropzone.classList.add('dragging'); }));
['dragleave', 'drop'].forEach(event => dropzone.addEventListener(event, e => { e.preventDefault(); dropzone.classList.remove('dragging'); }));
dropzone.addEventListener('drop', event => selectFile(event.dataTransfer.files[0]));

detectButton.addEventListener('click', async () => {
  if (!selectedFile) return;
  detectButton.disabled = true; detectButton.classList.add('loading'); detectButton.textContent = 'Detecting…'; showStatus('Analyzing your image locally…');
  try {
    const form = new FormData(); form.append('image', selectedFile);
    const response = await fetch('/api/detect', { method: 'POST', body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || 'Detection failed.');
    resultImage.src = payload.image; downloadButton.href = payload.image;
    comparison.classList.remove('hidden'); detectionsPanel.classList.remove('hidden');
    countBadge.textContent = payload.detections.length;
    detectionList.replaceChildren();
    if (payload.detections.length) {
      payload.detections.forEach(({ name, confidence }) => {
        const item = document.createElement('li');
        item.className = 'detection';
        item.textContent = `${name} - ${confidence.toFixed(1)}%`;
        detectionList.append(item);
      });
    } else {
      const item = document.createElement('li'); item.textContent = 'No objects detected in this image.'; detectionList.append(item);
    }
    showStatus(payload.message, 'success');
  } catch (error) { showStatus(error.message || 'Something went wrong. Please try again.', 'error'); }
  finally { detectButton.disabled = false; detectButton.classList.remove('loading'); detectButton.textContent = 'Detect Objects'; }
});
