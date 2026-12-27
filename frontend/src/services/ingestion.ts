export function isIngestionPending(status?: string) {
  return status === 'queued' || status === 'processing';
}
