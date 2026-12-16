import 'package:flutter/material.dart';

import '../services/bird_catalog_service.dart';
import '../theme/app_theme.dart';
import '../widgets/bird_avatar.dart';
import 'species_detail_page.dart';

class BrowseBirdsPage extends StatefulWidget {
  const BrowseBirdsPage({super.key});

  @override
  State<BrowseBirdsPage> createState() => _BrowseBirdsPageState();
}

class _BrowseBirdsPageState extends State<BrowseBirdsPage> {
  String _query = '';

  @override
  Widget build(BuildContext context) {
    final all = BirdCatalogService.instance.all;
    final filtered = _query.trim().isEmpty
        ? all
        : all.where((b) {
            final q = _query.toLowerCase();
            return b.commonName.toLowerCase().contains(q) ||
                b.scientificName.toLowerCase().contains(q) ||
                b.marathiName.contains(q) ||
                b.marathiRoman.toLowerCase().contains(q);
          }).toList();

    return Scaffold(
      appBar: AppBar(
        title: Text(
          'Pakshi · पक्षी (${all.length})',
          style: AppTheme.serifTitle(fontSize: 22, color: Colors.white),
        ),
      ),
      body: Column(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 14, 16, 8),
            child: TextField(
              onChanged: (v) => setState(() => _query = v),
              decoration: InputDecoration(
                hintText: 'Search English, Marathi, or scientific name...',
                prefixIcon: const Icon(Icons.search_rounded),
                filled: true,
                fillColor: PakshiColors.cardSurface,
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(16),
                  borderSide: const BorderSide(color: PakshiColors.cardBorder),
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(16),
                  borderSide: const BorderSide(color: PakshiColors.cardBorder),
                ),
              ),
            ),
          ),
          Expanded(
            child: ListView.separated(
              padding: const EdgeInsets.fromLTRB(16, 8, 16, 24),
              itemCount: filtered.length,
              separatorBuilder: (_, _) => const SizedBox(height: 10),
              itemBuilder: (context, index) {
                final info = filtered[index];
                return Card(
                  child: ListTile(
                    contentPadding: const EdgeInsets.symmetric(
                      horizontal: 14,
                      vertical: 8,
                    ),
                    leading: BirdAvatar(info: info, size: 56, borderRadius: 12),
                    title: Text(
                      info.commonName,
                      style: AppTheme.serifTitle(fontSize: 17),
                    ),
                    subtitle: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          info.scientificName,
                          style: const TextStyle(
                            fontSize: 12.5,
                            fontStyle: FontStyle.italic,
                          ),
                        ),
                        Text(
                          info.pakshiLabel,
                          style: const TextStyle(
                            fontSize: 12.5,
                            fontWeight: FontWeight.w700,
                            color: PakshiColors.forestPrimary,
                          ),
                        ),
                      ],
                    ),
                    trailing: const Icon(Icons.chevron_right_rounded),
                    onTap: () {
                      Navigator.of(context).push(
                        MaterialPageRoute(
                          builder: (_) => SpeciesDetailPage(info: info),
                        ),
                      );
                    },
                  ),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
