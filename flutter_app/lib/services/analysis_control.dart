class AnalysisCancellationToken {
  bool _cancelled = false;

  bool get isCancelled => _cancelled;

  void cancel() {
    _cancelled = true;
  }
}

class AnalysisCancelledException implements Exception {
  const AnalysisCancelledException([this.message = 'Analysis was cancelled.']);

  final String message;

  @override
  String toString() => message;
}
