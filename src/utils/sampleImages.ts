export function drawSampleImage(canvas: HTMLCanvasElement, sampleId: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      reject(new Error('Canvas 2D context unavailable.'));
      return;
    }

    const img = new Image();
    img.onload = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      resolve();
    };
    img.onerror = () => {
      reject(new Error(`Failed to load CIFAR-10 sample image: /samples/${sampleId}.png`));
    };
    img.src = `/samples/${sampleId}.png`;
  });
}
