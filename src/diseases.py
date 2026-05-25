from __future__ import annotations

from typing import Final

DEFAULT_ADVICE: Final[str] = (
    "Inspect the plant closely, remove heavily infected leaves, and keep the area dry and well ventilated. "
    "Use clean tools, avoid overhead watering, and monitor nearby plants for early spread."
)

DISEASE_RECOMMENDATIONS: dict[str, dict[str, str]] = {
    "Apple___Apple_scab": {
        "summary": "Apple scab is a fungal disease that causes dark lesions and premature leaf drop.",
        "advice": "Remove fallen leaves, prune for airflow, and apply a labeled fungicide during the early season. Avoid wetting the foliage at night and sanitize pruning tools after use.",
    },
    "Apple___Black_rot": {
        "summary": "Black rot damages fruit, leaves, and branches on apple trees.",
        "advice": "Prune out infected wood, destroy mummified fruit, and keep the canopy open for airflow. A preventative fungicide program can help protect healthy growth during the season.",
    },
    "Apple___Cedar_apple_rust": {
        "summary": "Cedar apple rust creates orange spots and weakens leaf health.",
        "advice": "Remove nearby cedar galls when possible and apply protective fungicide early in spring. Water at the soil level and keep trees properly spaced to reduce humidity around the leaves.",
    },
    "Apple___healthy": {
        "summary": "The plant appears healthy and shows no obvious disease symptoms.",
        "advice": "Continue good irrigation, monitor the leaves weekly, and maintain balanced nutrition. Preventive care and early inspection are the best way to keep the tree healthy.",
    },
    "Blueberry___healthy": {
        "summary": "The blueberry leaf appears healthy.",
        "advice": "Maintain acidic soil, mulch consistently, and monitor for leaf spotting after rain. Healthy plants benefit from steady moisture and good airflow around the canopy.",
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "summary": "Powdery mildew forms a white coating on leaves and young shoots.",
        "advice": "Prune crowded branches, remove infected foliage, and avoid overhead watering. If pressure is high, use a fungicide approved for powdery mildew on cherry trees.",
    },
    "Cherry_(including_sour)___healthy": {
        "summary": "The cherry leaf appears healthy.",
        "advice": "Continue regular scouting, irrigate at the base, and keep the canopy airy. Healthy management now prevents fungal issues later in the season.",
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "summary": "Gray leaf spot reduces photosynthetic area and can spread quickly in warm, humid conditions.",
        "advice": "Rotate crops, remove infected residue, and choose resistant varieties where possible. Apply a fungicide if local pressure is high and maintain proper spacing for airflow.",
    },
    "Corn_(maize)___Common_rust_": {
        "summary": "Common rust appears as rust-colored pustules on corn leaves.",
        "advice": "Scout fields regularly and prioritize resistant varieties for future planting. If disease pressure is severe, a fungicide may reduce spread when applied early.",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "summary": "Northern leaf blight produces elongated lesions and can reduce yield.",
        "advice": "Use crop rotation, till infected residue, and plant resistant hybrids when available. A timely fungicide can help when symptoms first appear and weather remains favorable to disease.",
    },
    "Corn_(maize)___healthy": {
        "summary": "The corn leaf appears healthy.",
        "advice": "Keep monitoring after rainfall, maintain balanced fertilization, and avoid unnecessary leaf stress. Strong field hygiene supports long-term plant health.",
    },
    "Grape___Black_rot": {
        "summary": "Black rot can cause leaf spots and fruit decay in grapevines.",
        "advice": "Remove infected fruit clusters, prune for airflow, and apply a fungicide during vulnerable growth stages. Clean up plant debris at the end of the season to reduce overwintering spores.",
    },
    "Grape___Esca_(Black_Measles)": {
        "summary": "Esca weakens vines and causes striped or scorched leaves.",
        "advice": "Prune carefully during dry weather, remove severely affected wood, and minimize trunk wounds. Good vineyard sanitation and balanced irrigation help slow further decline.",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "summary": "Leaf blight causes angular leaf spots and defoliation.",
        "advice": "Remove infected leaves, improve airflow, and avoid prolonged leaf wetness. A preventive fungicide program may be useful during humid periods.",
    },
    "Grape___healthy": {
        "summary": "The grape leaf appears healthy.",
        "advice": "Keep canopy management consistent, inspect vines after rain, and maintain clean irrigation practices. Early prevention is more effective than late treatment.",
    },
    "Peach___Bacterial_spot": {
        "summary": "Bacterial spot causes dark lesions that can damage fruit quality.",
        "advice": "Avoid overhead watering, prune for air circulation, and remove infected leaves when practical. Copper-based sprays can help under recommended local guidance.",
    },
    "Peach___healthy": {
        "summary": "The peach leaf appears healthy.",
        "advice": "Continue regular scouting and maintain balanced watering and nutrition. Healthy orchard hygiene reduces the chance of bacterial problems later.",
    },
    "Pepper,_bell___Bacterial_spot": {
        "summary": "Bacterial spot causes leaf lesions and can spread through wet conditions.",
        "advice": "Remove infected material, avoid splashing water on leaves, and sanitize tools between plants. Copper treatments may help reduce further spread when used according to label instructions.",
    },
    "Pepper,_bell___healthy": {
        "summary": "The pepper leaf appears healthy.",
        "advice": "Maintain consistent irrigation at the base and inspect leaves weekly. Early observation keeps the crop protected before symptoms develop.",
    },
    "Potato___Early_blight": {
        "summary": "Early blight forms concentric leaf spots and weakens potato plants.",
        "advice": "Remove infected leaves, mulch properly, and rotate crops away from potatoes for several seasons. Use a labeled fungicide if the disease is advancing during warm, humid weather.",
    },
    "Potato___Late_blight": {
        "summary": "Late blight spreads quickly and can severely damage potato foliage and tubers.",
        "advice": "Destroy infected plants promptly, avoid overhead irrigation, and apply a late blight fungicide immediately if risk is confirmed. Preventive action is critical because this disease can spread very fast.",
    },
    "Potato___healthy": {
        "summary": "The potato leaf appears healthy.",
        "advice": "Keep scouting after rainy periods and maintain good field drainage. Healthy spacing and timely irrigation support resilient crop growth.",
    },
    "Tomato___Early_blight": {
        "summary": "Early blight is a common tomato fungal disease with brown leaf lesions.",
        "advice": "Remove lower infected leaves, mulch to reduce splash, and apply a fungicide if the disease is expanding. Water the soil instead of the foliage and increase plant spacing for better airflow.",
    },
    "Tomato___Late_blight": {
        "summary": "Late blight is a fast-moving disease that can destroy tomato foliage quickly.",
        "advice": "Remove infected plants immediately, avoid watering from above, and apply a blight-control fungicide as soon as possible. Check nearby plants daily because the disease can spread rapidly in wet conditions.",
    },
    "Tomato___Leaf_Mold": {
        "summary": "Leaf mold affects tomato leaves in warm, humid environments.",
        "advice": "Improve greenhouse or garden ventilation, prune dense growth, and avoid excess moisture on the leaves. Resistant varieties and a preventive fungicide can reduce future outbreaks.",
    },
    "Tomato___Septoria_leaf_spot": {
        "summary": "Septoria leaf spot causes small dark spots and leaf yellowing.",
        "advice": "Remove infected leaves, keep the lower canopy dry, and use mulch to limit soil splash. Crop rotation and sanitation are important to reduce reinfection next season.",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "summary": "Spider mites cause stippling, yellowing, and leaf stress.",
        "advice": "Rinse the undersides of leaves with water, remove heavily infested foliage, and support beneficial insects where possible. In severe cases, use a miticide labeled for edible crops.",
    },
    "Tomato___Target_Spot": {
        "summary": "Target spot creates circular lesions and reduces foliage quality.",
        "advice": "Prune for airflow, remove infected leaves, and avoid wet foliage late in the day. A fungicide may be needed when conditions favor rapid spread.",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "summary": "This viral disease causes curling leaves, yellowing, and growth decline.",
        "advice": "Remove infected plants, control whiteflies aggressively, and use reflective mulch or insect netting where possible. Because there is no cure, prevention and vector control are essential.",
    },
    "Tomato___Tomato_mosaic_virus": {
        "summary": "Tomato mosaic virus causes mottling, distortion, and reduced vigor.",
        "advice": "Destroy infected plants, disinfect tools, and avoid handling healthy plants after touching infected ones. Use certified disease-free seed and resistant varieties to reduce future risk.",
    },
    "Tomato___healthy": {
        "summary": "The tomato leaf appears healthy.",
        "advice": "Continue weekly scouting, water at the base, and keep the canopy open for airflow. Good garden hygiene and quick inspection help prevent disease pressure.",
    },
}
