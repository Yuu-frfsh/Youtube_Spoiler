// content.js
// Injected into YouTube pages. Watches for new comments via MutationObserver,
// calls the FastAPI backend to classify each comment, and injects spoiler warning
// badges with blur for detected spoilers.
