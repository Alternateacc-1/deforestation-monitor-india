// Overall accuracy against hand-labelled points and its standard error, as written in docs/RESULTS.md (a test compares
// them). Kept as plain JSON after "export default".
export default {
  "Hasdeo": { "U-Net": [77.0, 4.8], "LightGBM": [79.7, 4.8], "NDVI threshold": [79.7, 4.8] },
  "Singrauli": { "U-Net": [86.2, 4.1], "LightGBM": [87.1, 4.0], "NDVI threshold": [83.0, 4.7] }
};
