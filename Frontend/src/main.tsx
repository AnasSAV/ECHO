import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { loadModels } from './lib/models'
import './index.css'

const root = createRoot(document.getElementById("root")!);

// The server may offer more models than the built-in ones. Without an answer the app starts anyway.
Promise.race([loadModels(), new Promise(resolve => setTimeout(resolve, 3000))])
  .catch(error => console.error("Could not load the list of models:", error))
  .finally(() => root.render(<App />));
