import Foundation
import Vision

// Compare the full photographs using on-device Vision models. The Python caller
// supplies reduced copies of actual representatives in a private temp directory.
struct Photo: Encodable {
    let aesthetic: Float
    let framing: CGFloat?
    let utility: Bool
    let labels: [String]
    let descriptor: Data
}

@available(macOS 15, *)
func review(_ paths: [String]) throws -> [Photo] {
    var photos: [Photo] = []
    for path in paths {
        let photo = try autoreleasepool {
            let appearance = VNCalculateImageAestheticsScoresRequest()
            let features = VNGenerateImageFeaturePrintRequest()
            features.revision = VNGenerateImageFeaturePrintRequestRevision2
            let classify = VNClassifyImageRequest()
            let attention = VNGenerateAttentionBasedSaliencyImageRequest()
            let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path))
            try handler.perform([appearance, features, classify, attention])
            guard let print = features.results?.first, let score = appearance.results?.first else {
                throw NSError(domain: "PhotoReview", code: 1)
            }
            guard print.elementType == .float else {
                throw NSError(domain: "PhotoReview", code: 2)
            }
            let labels = (classify.results ?? []).filter { $0.confidence >= 0.2 }.prefix(4).map { $0.identifier }
            let framing = attention.results?.first?.salientObjects?.first.map { object in
                let box = object.boundingBox
                let area = box.width * box.height
                let center = 1 - min(1, hypot(box.midX - 0.5, box.midY - 0.5) * 1.6)
                let margin = min(box.minX, box.minY, 1 - box.maxX, 1 - box.maxY)
                let complete = min(1, max(0, margin / 0.05))
                return center * min(1, area / 0.16) * (0.6 + 0.4 * complete)
            }
            return Photo(aesthetic: score.overallScore, framing: framing, utility: score.isUtility, labels: labels, descriptor: print.data)
        }
        photos.append(photo)
    }
    return photos
}

if #available(macOS 15, *) {
    let result = try review(Array(CommandLine.arguments.dropFirst()))
    FileHandle.standardOutput.write(try JSONEncoder().encode(result))
} else {
    exit(2)
}
