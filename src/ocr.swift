// OCR helper for tingxie.py — prints recognized text lines, top-to-bottom.
// Usage: swift ocr.swift <image-path>
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write("usage: swift ocr.swift <image>\n".data(using: .utf8)!)
    exit(2)
}

let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = NSImage(contentsOf: url),
      let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    FileHandle.standardError.write("error: cannot load image \(url.path)\n".data(using: .utf8)!)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["en-US", "zh-Hans"]

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    FileHandle.standardError.write("error: OCR failed: \(error)\n".data(using: .utf8)!)
    exit(1)
}

let observations = request.results ?? []
// Sort top-to-bottom (Vision origin is bottom-left), then left-to-right.
let sorted = observations.sorted {
    let a = $0.boundingBox, b = $1.boundingBox
    if abs(a.midY - b.midY) > min(a.height, b.height) * 0.5 { return a.midY > b.midY }
    return a.minX < b.minX
}
for obs in sorted {
    if let candidate = obs.topCandidates(1).first {
        print(candidate.string)
    }
}
