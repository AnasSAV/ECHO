import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { loadDatasets } from './lib/datasets'
import { loadModels } from './lib/models'
import './index.css'

const root = createRoot(document.getElementById("root")!);

// The server knows which models and datasets there are. Without an answer the app starts anyway.
Promise.race([Promise.all([loadModels(), loadDatasets()]), new Promise(resolve => setTimeout(resolve, 3000))])
  .catch(error => console.error("Could not load the lists of models and datasets:", error))
  .finally(() => root.render(<App />));
