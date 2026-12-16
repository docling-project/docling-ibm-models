## [v4.0.6](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.6) - 2026-12-16

### Fix

* **tableformer:** Align ruled cells without word matching ([#219](https://github.com/docling-project/docling-ibm-models/issues/219)) ([`22320f1`](https://github.com/docling-project/docling-ibm-models/commit/22320f112f5c480bb2d834fb4ff3f7efc6812fcd))
* Allow opencv 5, add Python 3.15 and update locked deps ([#215](https://github.com/docling-project/docling-ibm-models/issues/215)) ([`6655c1e`](https://github.com/docling-project/docling-ibm-models/commit/6655c1ef1ac242eb97cd7e1145ea569e1f7ba473))

## [v4.0.5](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.5) - 2026-11-25

### Fix

* Allow huggingface_hub 2.x ([#207](https://github.com/docling-project/docling-ibm-models/issues/207)) ([`4f8bc20`](https://github.com/docling-project/docling-ibm-models/commit/4f8bc20708cb9c41ef9c3c9e5625ce220010b961))

## [v4.0.4](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.4) - 2026-10-21

### Fix

* Allow Pillow 13 ([#199](https://github.com/docling-project/docling-ibm-models/issues/199)) ([`a5b1a7f`](https://github.com/docling-project/docling-ibm-models/commit/a5b1a7f210c0b1724ae3b01bfbed600c6231e86e))

## [v4.0.3](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.3) - 2026-09-18

### Fix

* **tableformer:** Downgrade recovered-orphan log messages ([#189](https://github.com/docling-project/docling-ibm-models/issues/189)) ([`2057f3c`](https://github.com/docling-project/docling-ibm-models/commit/2057f3cbb33b37ed6f01656a8eaaa2db195574a1))

## [v4.0.2](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.2) - 2026-09-03

### Fix

* Exclude broken transformers versions ([#187](https://github.com/docling-project/docling-ibm-models/issues/187)) ([`6c36abf`](https://github.com/docling-project/docling-ibm-models/commit/6c36abf58fb27a1a5d801f8f1abe6afaa0362160))

## [v4.0.1](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.1) - 2026-09-01

### Fix

* **tableformer:** Consolidate post-processing source fixes (#176, #159, #175) ([#185](https://github.com/docling-project/docling-ibm-models/issues/185)) ([`b234bf1`](https://github.com/docling-project/docling-ibm-models/commit/b234bf1710c8d89c63088653c37857ef9ca60132))

### Performance

* **tableformer:** O(1) orphan pdf-cell lookup in recovery fallbacks ([#186](https://github.com/docling-project/docling-ibm-models/issues/186)) ([`bfa5c3c`](https://github.com/docling-project/docling-ibm-models/commit/bfa5c3caedaab7aeaff19a4195bc1791a4787195))

## [v4.0.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v4.0.0) - 2026-08-28

### Feature

* Remove unused models ([#184](https://github.com/docling-project/docling-ibm-models/issues/184)) ([`c875daf`](https://github.com/docling-project/docling-ibm-models/commit/c875dafeaa554fbf2d6be20fb4267794d855e0d8))

### Breaking

* remove unused models ([#184](https://github.com/docling-project/docling-ibm-models/issues/184)) ([`c875daf`](https://github.com/docling-project/docling-ibm-models/commit/c875dafeaa554fbf2d6be20fb4267794d855e0d8))

## [v3.15.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.15.0) - 2026-08-28

### Feature

* **reading-order:** Re-enable same-row left-to-right linking with additive r2l fix ([#163](https://github.com/docling-project/docling-ibm-models/issues/163)) ([`080aded`](https://github.com/docling-project/docling-ibm-models/commit/080aded1d4aa02c861d2e8f52f71a3465419e035))

### Fix

* Correct graphics-to-captions assignment in reading order ([#183](https://github.com/docling-project/docling-ibm-models/issues/183)) ([`cfd1d08`](https://github.com/docling-project/docling-ibm-models/commit/cfd1d08a8b648d8a597b0b023c7b123aa6a611c1))
* **deps:** Exclude transformers 5.13.0, which breaks the image-processor registration ([#178](https://github.com/docling-project/docling-ibm-models/issues/178)) ([`5354f0f`](https://github.com/docling-project/docling-ibm-models/commit/5354f0fc0f2f35c246ccc29eccfe600f2d5a3008))
* UnboundLocalError in predict_dummy when no bboxes are detected ([#147](https://github.com/docling-project/docling-ibm-models/issues/147)) ([`6974dfe`](https://github.com/docling-project/docling-ibm-models/commit/6974dfe792a621825474897051b07d025b593fab))
* **tf_cell_matcher:** Correct the vertical non-overlap check in find_intersection (#142) ([#177](https://github.com/docling-project/docling-ibm-models/issues/177)) ([`a81c60a`](https://github.com/docling-project/docling-ibm-models/commit/a81c60aa7fea2ec9d4307adbb9864e5267d4848b))
* **list_item_normalizer:** Keep multi-line list item text (#179) ([#181](https://github.com/docling-project/docling-ibm-models/issues/181)) ([`36fe1d0`](https://github.com/docling-project/docling-ibm-models/commit/36fe1d03d26a82ac01b18154fca1e23313432e46))

### Performance

* Cache per-instance logger in _log() to remove millions of get_custom_logger calls ([#182](https://github.com/docling-project/docling-ibm-models/issues/182)) ([`68c83ea`](https://github.com/docling-project/docling-ibm-models/commit/68c83ea62ff75d6dc91a7893f7cb2e38a62e74a4))

## [v3.14.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.14.0) - 2026-08-11

### Feature

* **pdf:** Recognize compound and hierarchical list-item markers ([#169](https://github.com/docling-project/docling-ibm-models/issues/169)) ([`5787142`](https://github.com/docling-project/docling-ibm-models/commit/5787142002b4063efe30f172dd91fbc7a94b43a6))

### Fix

* **reading-order:** Keep sequence-interruption query rectangle well-formed ([#174](https://github.com/docling-project/docling-ibm-models/issues/174)) ([`b865f71`](https://github.com/docling-project/docling-ibm-models/commit/b865f715282f869108fb32ff68e82b2c09b5dcdb))

## [v3.13.3](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.13.3) - 2026-06-04

### Fix

* Pin transformers<5.9.0 to solve MPS issue ([#164](https://github.com/docling-project/docling-ibm-models/issues/164)) ([`1483008`](https://github.com/docling-project/docling-ibm-models/commit/1483008421c097ba12029333cb1c15ec1a488805))

### Documentation

* **security:** Document security processes ([#160](https://github.com/docling-project/docling-ibm-models/issues/160)) ([`cddcfae`](https://github.com/docling-project/docling-ibm-models/commit/cddcfaea7a5f0b54101b6dfbc678d058d81ad8cc))

## [v3.13.2](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.13.2) - 2026-04-23

### Fix

* Load code formula model with `weights_only=True` ([#158](https://github.com/docling-project/docling-ibm-models/issues/158)) ([`2ebbcad`](https://github.com/docling-project/docling-ibm-models/commit/2ebbcad084e5df031d1835638bf865b0a0af22c0))

## [v3.13.1](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.13.1) - 2026-04-22

### Fix

* Load TableFormer model with torch.load(..., weights_only=True) ([#157](https://github.com/docling-project/docling-ibm-models/issues/157)) ([`3761073`](https://github.com/docling-project/docling-ibm-models/commit/376107329cad70d41189e37fea3d9352328e4f84))
* Extend predict_merges patterns for soft hyphen and Unicode letters ([#155](https://github.com/docling-project/docling-ibm-models/issues/155)) ([`c5e0d0f`](https://github.com/docling-project/docling-ibm-models/commit/c5e0d0f6166f61048f57cd5faba9a0180c806b67))
* Chain merge continuations instead of stopping after one pair ([#156](https://github.com/docling-project/docling-ibm-models/issues/156)) ([`d041ecc`](https://github.com/docling-project/docling-ibm-models/commit/d041ecc71161fa82c5f4893e31ff57d44ec6bf1b))

## [v3.13.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.13.0) - 2026-03-27

### Feature

* Transformers to v5 ([#151](https://github.com/docling-project/docling-ibm-models/issues/151)) ([`4fa73b9`](https://github.com/docling-project/docling-ibm-models/commit/4fa73b93572a396ca10501ea9c6b83096dea2ff3))

## [v3.12.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.12.0) - 2026-03-09

### Feature

* TableFormer v2 ([#149](https://github.com/docling-project/docling-ibm-models/issues/149)) ([`b99c955`](https://github.com/docling-project/docling-ibm-models/commit/b99c955aaf9f3e44d5845ee5a3df059f477fc864))

## [v3.11.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.11.0) - 2026-01-23

### Feature

* Drop python 3.9 ([#144](https://github.com/docling-project/docling-ibm-models/issues/144)) ([`d27b0f1`](https://github.com/docling-project/docling-ibm-models/commit/d27b0f1a57da6521cfaec0df06106de70dc8b626))

## [v3.10.3](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.10.3) - 2025-12-01

### Fix

* Deterministic page sorting in reading-order model ([#141](https://github.com/docling-project/docling-ibm-models/issues/141)) ([`15ff139`](https://github.com/docling-project/docling-ibm-models/commit/15ff13940c1345b936978eafefab659b4d4a3488))

## [v3.10.2](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.10.2) - 2025-10-28

### Fix

* ReadingOrderPredictor: Make _predict_page threadsafe ([#137](https://github.com/docling-project/docling-ibm-models/issues/137)) ([`78473fe`](https://github.com/docling-project/docling-ibm-models/commit/78473fe844d6ef2a18e470b1331d3aef10e3d7f5))

## [v3.10.1](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.10.1) - 2025-10-22

### Fix

* Replace the depth-first-search implementations in ReadingOrderPredictor with non-recursive ones ([#135](https://github.com/docling-project/docling-ibm-models/issues/135)) ([`78720cb`](https://github.com/docling-project/docling-ibm-models/commit/78720cb67b6b023183c07a785ddf33cac144f212))

## [v3.10.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.10.0) - 2025-10-17

### Feature

* Support for python 3.14 ([#131](https://github.com/docling-project/docling-ibm-models/issues/131)) ([`e21d57c`](https://github.com/docling-project/docling-ibm-models/commit/e21d57cf79eb14be7409e1efab301187f65fd933))

### Fix

* Allow flexibility for opencv ([#130](https://github.com/docling-project/docling-ibm-models/issues/130)) ([`b9ff7eb`](https://github.com/docling-project/docling-ibm-models/commit/b9ff7eb3e2d03068bd451f11da2d6dac4a5dab0b))

## [v3.9.1](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.9.1) - 2025-09-03

### Fix

* ReadingOrderPredictor: Improve the algorithm for the bounding boxes dilation ([#128](https://github.com/docling-project/docling-ibm-models/issues/128)) ([`82372a1`](https://github.com/docling-project/docling-ibm-models/commit/82372a1a340a4c25de1f30d3cf9fbbe21ebb0da6))

## [v3.9.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.9.0) - 2025-07-23

### Feature

* Add predict_batch to layout predictor ([#125](https://github.com/docling-project/docling-ibm-models/issues/125)) ([`93ce0ba`](https://github.com/docling-project/docling-ibm-models/commit/93ce0ba4e97d46e37c3e29d578dd9dbbd56b83e5))

## [v3.8.2](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.8.2) - 2025-07-18

### Fix

* Use device_map for transformer models ([#124](https://github.com/docling-project/docling-ibm-models/issues/124)) ([`58656c3`](https://github.com/docling-project/docling-ibm-models/commit/58656c319593708b341c3a350ffaeb87d0bc9d63))
* Improve calculation of num_cols and num_rows ([#126](https://github.com/docling-project/docling-ibm-models/issues/126)) ([`a45d146`](https://github.com/docling-project/docling-ibm-models/commit/a45d1460161e50733336118c2559118ff192ea30))

## [v3.8.1](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.8.1) - 2025-07-10

### Fix

* Table cell alignment regression ([#122](https://github.com/docling-project/docling-ibm-models/issues/122)) ([`389161c`](https://github.com/docling-project/docling-ibm-models/commit/389161caf0630e740de3063cb14c8ada39fc7296))

## [v3.8.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.8.0) - 2025-07-09

### Feature

* Refactor the LayoutPredictor to support all layout models ([#121](https://github.com/docling-project/docling-ibm-models/issues/121)) ([`505fbf4`](https://github.com/docling-project/docling-ibm-models/commit/505fbf4841e362ed7812d48ad08295ca8434e645))

## [v3.7.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.7.0) - 2025-07-04

### Feature

* Add `enumerated` field inference to `ListItemMarkerProcessor` ([#119](https://github.com/docling-project/docling-ibm-models/issues/119)) ([`a7fa2b8`](https://github.com/docling-project/docling-ibm-models/commit/a7fa2b819939adf94cfe7bd32425b0a75f7af18f))

### Fix

* Secure torch model inits with global locks ([#120](https://github.com/docling-project/docling-ibm-models/issues/120)) ([`bfef09c`](https://github.com/docling-project/docling-ibm-models/commit/bfef09c45c8fddae8853413d11a644fbefd18dc4))

## [v3.6.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.6.0) - 2025-06-20

### Feature

* Add initial rule-based model to identify ListItem markers ([#113](https://github.com/docling-project/docling-ibm-models/issues/113)) ([`e063b97`](https://github.com/docling-project/docling-ibm-models/commit/e063b973897ccafbd58964079fe63230900c2419))

## [v3.5.0](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.5.0) - 2025-06-18

### Feature

* Performance optimizations for reading order and table model ([#115](https://github.com/docling-project/docling-ibm-models/issues/115)) ([`0758ad1`](https://github.com/docling-project/docling-ibm-models/commit/0758ad10d2d785d83b6541488a70d35befe004e5))

## [v3.4.4](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.4.4) - 2025-06-03

### Fix

* Remove deps constraints ([#111](https://github.com/docling-project/docling-ibm-models/issues/111)) ([`b2c091f`](https://github.com/docling-project/docling-ibm-models/commit/b2c091fde6927f70bc760342f330b6f5c5dfe1f9))

## [v3.4.3](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.4.3) - 2025-05-08

### Fix

* Python3.13 dependencies compatibility ([#91](https://github.com/docling-project/docling-ibm-models/issues/91)) ([`3adaf74`](https://github.com/docling-project/docling-ibm-models/commit/3adaf7472dfba48360a9fac3ef314ba947148b77))

## [v3.4.2](https://github.com/docling-project/docling-ibm-models/releases/tag/v3.4.2) - 2025-04-23

### Fix

* Table model - optimizing align_table_cells_to_pdf in matching_post_cessor ([#93](https://github.com/docling-project/docling-ibm-models/issues/93)) ([`6b7b036`](https://github.com/docling-project/docling-ibm-models/commit/6b7b0363c680798f8dc85730be714cd8233f6fa8))

## [v3.4.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.4.1) - 2025-02-28

### Fix

* Remove regex warning in reading_order model ([#84](https://github.com/DS4SD/docling-ibm-models/issues/84)) ([`e22095b`](https://github.com/DS4SD/docling-ibm-models/commit/e22095be92021ea7b546ac98252a9380bb61d0be))

## [v3.4.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.4.0) - 2025-02-20

### Feature

* Add readingorder model ([#44](https://github.com/DS4SD/docling-ibm-models/issues/44)) ([`23c1696`](https://github.com/DS4SD/docling-ibm-models/commit/23c1696716d5d48d44ca2697232edd939cf3d25c))

### Fix

* Add CodeItem to caption linking algorithm in reading-order-model ([#81](https://github.com/DS4SD/docling-ibm-models/issues/81)) ([`c3b53a5`](https://github.com/DS4SD/docling-ibm-models/commit/c3b53a52bea8fcdd06d046b71fb42e2202a4635d))

## [v3.3.2](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.3.2) - 2025-02-13

### Fix

* Update Pillow constraints ([#80](https://github.com/DS4SD/docling-ibm-models/issues/80)) ([`4fa1828`](https://github.com/DS4SD/docling-ibm-models/commit/4fa18280b0f9e56af15fac77be98af7be7cec3b3))

## [v3.3.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.3.1) - 2025-02-06

### Fix

* Performance issue code formula model ([#78](https://github.com/DS4SD/docling-ibm-models/issues/78)) ([`b78d81f`](https://github.com/DS4SD/docling-ibm-models/commit/b78d81fe1ef605024785da6f39276d9d61f48c1f))
* Upgrade to code formula model v1.0.1 ([#75](https://github.com/DS4SD/docling-ibm-models/issues/75)) ([`d6a3549`](https://github.com/DS4SD/docling-ibm-models/commit/d6a354918145d9900ff7f05a5b4fc17bab1b31c2))
* Enable MyPy in pre-commit and refactor the code to fix all errors ([#74](https://github.com/DS4SD/docling-ibm-models/issues/74)) ([`a47673b`](https://github.com/DS4SD/docling-ibm-models/commit/a47673b9f3362868852d71792744684bd9c938a2))

## [v3.3.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.3.0) - 2025-01-24

### Feature

* New document figure classifier model ([#73](https://github.com/DS4SD/docling-ibm-models/issues/73)) ([`60807a7`](https://github.com/DS4SD/docling-ibm-models/commit/60807a7a72526d2cbcfd494210e580c7b8d21ae5))

## [v3.2.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.2.1) - 2025-01-22

### Fix

* Fixed prompt of code formula predictor ([#72](https://github.com/DS4SD/docling-ibm-models/issues/72)) ([`bdcc82f`](https://github.com/DS4SD/docling-ibm-models/commit/bdcc82f21e5bd886508592710eb440781bfeb919))

## [v3.2.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.2.0) - 2025-01-21

### Feature

* Code equation model ([#71](https://github.com/DS4SD/docling-ibm-models/issues/71)) ([`fa51a6c`](https://github.com/DS4SD/docling-ibm-models/commit/fa51a6c00e6e9f5ff8e392eccb2064970bc8ddc2))

## [v3.1.2](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.1.2) - 2025-01-10

### Fix

* Use old transformers version with old torch version ([#70](https://github.com/DS4SD/docling-ibm-models/issues/70)) ([`b3e072e`](https://github.com/DS4SD/docling-ibm-models/commit/b3e072e193482088e58b5e76216cb86e26e7f52e))

## [v3.1.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.1.1) - 2025-01-09

### Fix

* Force numpy < 2.0.0 on mac intel ([#69](https://github.com/DS4SD/docling-ibm-models/issues/69)) ([`7f9365f`](https://github.com/DS4SD/docling-ibm-models/commit/7f9365f1bc7c867d6621272a02cef34367d12055))

## [v3.1.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.1.0) - 2024-12-13

### Feature

* Add arguments for LayoutPredictor ([#66](https://github.com/DS4SD/docling-ibm-models/issues/66)) ([`fe6a476`](https://github.com/DS4SD/docling-ibm-models/commit/fe6a476ab549eec5b75eb2296ab1182ecb8a7412))

## [v3.0.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v3.0.0) - 2024-12-11

### Feature

* New API for models initialization with accelerators parameters. Use HF implementation for LayoutPredictor. Migrate models to safetensors format. ([#50](https://github.com/DS4SD/docling-ibm-models/issues/50)) ([`04295b2`](https://github.com/DS4SD/docling-ibm-models/commit/04295b2dd36a20f88d03b3bcc971097d0a0cd9d6))

### Breaking

* New API for models initialization with accelerators parameters. Use HF implementation for LayoutPredictor. Migrate models to safetensors format. ([#50](https://github.com/DS4SD/docling-ibm-models/issues/50)) ([`04295b2`](https://github.com/DS4SD/docling-ibm-models/commit/04295b2dd36a20f88d03b3bcc971097d0a0cd9d6))

## [v2.0.8](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.8) - 2024-12-11

### Fix

* Remove print statements ([#63](https://github.com/DS4SD/docling-ibm-models/issues/63)) ([`da13863`](https://github.com/DS4SD/docling-ibm-models/commit/da13863034a897be96e0768671ee348a7051cf90))

## [v2.0.7](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.7) - 2024-12-02

### Fix

* Improve numpy compatibility pinning ([#57](https://github.com/DS4SD/docling-ibm-models/issues/57)) ([`de2f241`](https://github.com/DS4SD/docling-ibm-models/commit/de2f241ea8577636bd72367a97691613e93e20de))

## [v2.0.6](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.6) - 2024-11-20

### Fix

* Python3.9 support ([#54](https://github.com/DS4SD/docling-ibm-models/issues/54)) ([`e2b19d9`](https://github.com/DS4SD/docling-ibm-models/commit/e2b19d930279c150557af33f2b08d7abb1f47428))

## [v2.0.5](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.5) - 2024-11-20

### Fix

* Removing dependency from mean_average_precision package (not in use) ([#53](https://github.com/DS4SD/docling-ibm-models/issues/53)) ([`65affef`](https://github.com/DS4SD/docling-ibm-models/commit/65affef1f3ff209a8cdae4201aaaad8872d1069b))

## [v2.0.4](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.4) - 2024-11-18

### Fix

* Remove lxml deps ([#51](https://github.com/DS4SD/docling-ibm-models/issues/51)) ([`7a0cbde`](https://github.com/DS4SD/docling-ibm-models/commit/7a0cbde7e0638bbd91d5905ae457fdcb299ee87f))

## [v2.0.3](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.3) - 2024-10-30

### Fix

* Simplify torch dependencies in the wheels ([#45](https://github.com/DS4SD/docling-ibm-models/issues/45)) ([`bca09f8`](https://github.com/DS4SD/docling-ibm-models/commit/bca09f8331934120e6f542d15aa871f1153ae140))

## [v2.0.2](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.2) - 2024-10-29

### Fix

* **LayoutPredictor:** Ensure that the predicted bboxes are minmaxed inside the image boundaries ([#42](https://github.com/DS4SD/docling-ibm-models/issues/42)) ([`216cee0`](https://github.com/DS4SD/docling-ibm-models/commit/216cee081a1ae8be264074e6d54cff27bf6984cf))

## [v2.0.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.1) - 2024-10-16

### Fix

* Numpy with python 3.13 support ([#39](https://github.com/DS4SD/docling-ibm-models/issues/39)) ([`4fddc45`](https://github.com/DS4SD/docling-ibm-models/commit/4fddc45cd7b7684a28b5556cbf0681540d5d4010))

## [v2.0.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v2.0.0) - 2024-10-03

### Feature

* Release v2.0.0 with only torch models ([#38](https://github.com/DS4SD/docling-ibm-models/issues/38)) ([`8719555`](https://github.com/DS4SD/docling-ibm-models/commit/8719555d661dde491667e76d3de6abcd3d1b25bd))

### Breaking

* release v2.0.0 with only torch models ([#38](https://github.com/DS4SD/docling-ibm-models/issues/38)) ([`8719555`](https://github.com/DS4SD/docling-ibm-models/commit/8719555d661dde491667e76d3de6abcd3d1b25bd))

## [v1.4.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.4.0) - 2024-10-03

### Feature

* Migration from onnx to pytorch script ([#37](https://github.com/DS4SD/docling-ibm-models/issues/37)) ([`59e2941`](https://github.com/DS4SD/docling-ibm-models/commit/59e2941f41e4d419ab650d58e7ca1a667ae31002))

## [v1.3.3](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.3.3) - 2024-10-01

### Fix

* Put back in common.py the function `read_config()`. Extend the unit tests. ([#36](https://github.com/DS4SD/docling-ibm-models/issues/36)) ([`d0bdb22`](https://github.com/DS4SD/docling-ibm-models/commit/d0bdb22b1535bfe118e7ec88ea9f2b17ca4469e8))

## [v1.3.2](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.3.2) - 2024-09-30

### Fix

* Remove left-over code which is not needed for prediction ([#35](https://github.com/DS4SD/docling-ibm-models/issues/35)) ([`b6ba0c7`](https://github.com/DS4SD/docling-ibm-models/commit/b6ba0c7749177eb25c3ef79188f2508be211150a))

## [v1.3.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.3.1) - 2024-09-27

### Fix

* Pinned opencv-python-headless to version "4.6.0.66" ([#34](https://github.com/DS4SD/docling-ibm-models/issues/34)) ([`484340f`](https://github.com/DS4SD/docling-ibm-models/commit/484340fd1a3a7a31babaf2306496c083b56e4c50))

## [v1.3.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.3.0) - 2024-09-23

### Feature

* Extend the tests and demo to first download the model files from HF. Add the pytest in GitHub workflow ( #30) ([`79888d0`](https://github.com/DS4SD/docling-ibm-models/commit/79888d0b87172af43f2585b54e974e54130bab4e))

## [v1.2.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.2.1) - 2024-09-18

### Fix

* Safer bbox processing ([#27](https://github.com/DS4SD/docling-ibm-models/issues/27)) ([`d37272e`](https://github.com/DS4SD/docling-ibm-models/commit/d37272eb8e441045dc7c903530db4d1afd051f3e))
* Make col/row re-sorting optional on TF predictor (#19) [skip ci] ([`7e9758c`](https://github.com/DS4SD/docling-ibm-models/commit/7e9758c684317143ffd7bbfba71ad8d8328854b7))

## [v1.2.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.2.0) - 2024-09-17

### Feature

* **LayoutPredictor:** Introduce black-listed classes which are filtered out from the response. ([#26](https://github.com/DS4SD/docling-ibm-models/issues/26)) ([`86a6a50`](https://github.com/DS4SD/docling-ibm-models/commit/86a6a5071bd84dd2b6806ac413a3163e78b6127f))

## [v1.1.7](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.7) - 2024-09-05

### Fix

* Validation and typechecks in TF post processing and OTSL to HTML conversion function ([#18](https://github.com/DS4SD/docling-ibm-models/issues/18)) ([`d607914`](https://github.com/DS4SD/docling-ibm-models/commit/d60791489596c4052b853d3c1dc559ba026a9f77))

## [v1.1.6](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.6) - 2024-09-03

### Fix

* TableFormer raises IndexError: too many indices for array ([`ad494ca`](https://github.com/DS4SD/docling-ibm-models/commit/ad494caaaceb46fcd99054dba70c10fc688a57e6))

## [v1.1.5](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.5) - 2024-08-29

### Fix

* **poetry:** Remove unused dependencies from toml. Update lock. ([#16](https://github.com/DS4SD/docling-ibm-models/issues/16)) ([`3792577`](https://github.com/DS4SD/docling-ibm-models/commit/379257780f12a26770a93a0e3dbf61e36531affc))

## [v1.1.4](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.4) - 2024-08-28

### Fix

* Fix torch dependency for Intel Macs ([#15](https://github.com/DS4SD/docling-ibm-models/issues/15)) ([`12153f8`](https://github.com/DS4SD/docling-ibm-models/commit/12153f829f2ccf25ab03a12924982b1220bf9d6e))

## [v1.1.3](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.3) - 2024-08-27

### Fix

* Table cell overlap removal in TF post-processing: ([#10](https://github.com/DS4SD/docling-ibm-models/issues/10)) ([`e8f396d`](https://github.com/DS4SD/docling-ibm-models/commit/e8f396d19a277b0f3147c3ac3af0b5e452912879))

## [v1.1.2](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.2) - 2024-08-21

### Fix

* Align to use opencv-python-headless ([#12](https://github.com/DS4SD/docling-ibm-models/issues/12)) ([`22097fb`](https://github.com/DS4SD/docling-ibm-models/commit/22097fb3a451c9a2e4531666f96b4a126701b3b4))

## [v1.1.1](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.1) - 2024-08-14

### Fix

* Allow newer torch and update deps ([#9](https://github.com/DS4SD/docling-ibm-models/issues/9)) ([`79e389a`](https://github.com/DS4SD/docling-ibm-models/commit/79e389a60f2fb9295617198d6985957aab53f04d))

## [v1.1.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.1.0) - 2024-07-18

### Feature

* Switch to python3.10. Update poetry files, readme.md, contributing.md ([`b9efd29`](https://github.com/DS4SD/docling-ibm-models/commit/b9efd29dae7de59547be9eca457a227b871fa03e))

### Documentation

* Optimize images ([#6](https://github.com/DS4SD/docling-ibm-models/issues/6)) ([`cbfcd4e`](https://github.com/DS4SD/docling-ibm-models/commit/cbfcd4e9f2f9ba840eec034045c8b410ad83df44))

## [v1.0.0](https://github.com/DS4SD/docling-ibm-models/releases/tag/v1.0.0) - 2024-07-16

### Feature

* First ci release ([#5](https://github.com/DS4SD/docling-ibm-models/issues/5)) ([`1c45cb5`](https://github.com/DS4SD/docling-ibm-models/commit/1c45cb5d81f88e2aaf99864b9df5d80b20d6ce94))

### Breaking

* first ci release ([#5](https://github.com/DS4SD/docling-ibm-models/issues/5)) ([`1c45cb5`](https://github.com/DS4SD/docling-ibm-models/commit/1c45cb5d81f88e2aaf99864b9df5d80b20d6ce94))

