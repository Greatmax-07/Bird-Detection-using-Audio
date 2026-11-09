class OfflineEngineStatus {
  const OfflineEngineStatus({
    required this.ready,
    required this.classCount,
    required this.birdnetMappedClasses,
    required this.params,
  });

  final bool ready;
  final int classCount;
  final int birdnetMappedClasses;
  final Map<String, double> params;
}
