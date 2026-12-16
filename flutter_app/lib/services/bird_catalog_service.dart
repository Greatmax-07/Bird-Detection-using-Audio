import 'dart:convert';

import 'package:flutter/services.dart';

class BirdSpeciesInfo {
  const BirdSpeciesInfo({
    required this.index,
    required this.key,
    required this.slug,
    required this.commonName,
    required this.scientificName,
    required this.marathiName,
    required this.marathiRoman,
    required this.description,
    required this.size,
    required this.iucnStatus,
    required this.habitat,
    required this.diet,
    required this.trackColor,
    required this.assetImage,
    required this.hasBundledImage,
  });

  final int index;
  final String key;
  final String slug;
  final String commonName;
  final String scientificName;
  final String marathiName;
  final String marathiRoman;
  final String description;
  final String size;
  final String iucnStatus;
  final String habitat;
  final String diet;
  final Color trackColor;
  final String assetImage;
  final bool hasBundledImage;

  String get pakshiLabel => 'पक्षी: $marathiName · $marathiRoman';
  String get pakshiDetailLabel => 'Pakshi name: $marathiName · $marathiRoman';

  factory BirdSpeciesInfo.fromJson(
    Map<String, dynamic> json, {
    required bool hasBundledImage,
  }) {
    final hex = (json['track_color'] as String? ?? '#2D6A4F').replaceAll('#', '');
    final colorValue = int.tryParse('FF$hex', radix: 16) ?? 0xFF2D6A4F;
    return BirdSpeciesInfo(
      index: (json['index'] as num?)?.toInt() ?? 0,
      key: json['key'] as String? ?? '',
      slug: json['slug'] as String? ?? '',
      commonName: json['common_name'] as String? ?? '',
      scientificName: json['scientific_name'] as String? ?? '',
      marathiName: json['marathi_name'] as String? ?? 'पक्षी',
      marathiRoman: json['marathi_roman'] as String? ?? 'pakshi',
      description: json['description'] as String? ?? '',
      size: json['size'] as String? ?? 'About 20 cm',
      iucnStatus: json['iucn_status'] as String? ?? 'Least Concern',
      habitat: json['habitat'] as String? ?? 'Woodland, scrub',
      diet: json['diet'] as String? ?? 'Insects, seeds',
      trackColor: Color(colorValue),
      assetImage: json['asset_image'] as String? ?? '',
      hasBundledImage: hasBundledImage,
    );
  }
}

class BirdCatalogService {
  BirdCatalogService._();

  static final BirdCatalogService instance = BirdCatalogService._();

  final Map<String, BirdSpeciesInfo> _byNormalizedKey = {};
  final List<BirdSpeciesInfo> _all = [];
  bool _loaded = false;

  List<BirdSpeciesInfo> get all => List.unmodifiable(_all);

  Future<void> ensureLoaded() async {
    if (_loaded) return;
    final raw = await rootBundle.loadString('assets/data/birds_maharashtra.json');
    final decoded = jsonDecode(raw) as Map<String, dynamic>;

    AssetManifest? manifest;
    try {
      manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
    } catch (_) {
      manifest = null;
    }
    final availableAssets = manifest?.listAssets().toSet() ?? const <String>{};

    _byNormalizedKey.clear();
    _all.clear();

    for (final entry in decoded.entries) {
      final map = entry.value as Map<String, dynamic>;
      final imgPath = map['asset_image'] as String? ?? '';
      final info = BirdSpeciesInfo.fromJson(
        map,
        hasBundledImage: imgPath.isNotEmpty && availableAssets.contains(imgPath),
      );
      _all.add(info);
      _byNormalizedKey[_normalize(info.key)] = info;
      _byNormalizedKey[_normalize(info.commonName)] = info;
    }
    _all.sort((a, b) => a.commonName.compareTo(b.commonName));
    _loaded = true;
  }

  BirdSpeciesInfo lookup(String rawName) {
    final norm = _normalize(rawName);
    final hit = _byNormalizedKey[norm];
    if (hit != null) return hit;

    final clean = rawName.replaceAll('_', ' ').trim();
    return BirdSpeciesInfo(
      index: -1,
      key: rawName,
      slug: norm,
      commonName: clean,
      scientificName: clean,
      marathiName: 'पक्षी',
      marathiRoman: 'pakshi',
      description: 'Native Maharashtra bird species detected in acoustic survey.',
      size: 'About 22 cm',
      iucnStatus: 'Least Concern',
      habitat: 'Woodland, scrub',
      diet: 'Insects, seeds',
      trackColor: const Color(0xFF2D6A4F),
      assetImage: '',
      hasBundledImage: false,
    );
  }

  String _normalize(String input) {
    return input.toLowerCase().replaceAll('_', ' ').replaceAll(RegExp(r'\s+'), ' ').trim();
  }
}
